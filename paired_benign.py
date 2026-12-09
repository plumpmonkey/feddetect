"""Paired HalfBenign corpora with fresh, globally matched historical and stream roles.

Schema 3 is separate from the nested historical-export sampler. A corpus
contains one declared stream kind. Its source identities have a fixed owner; there is
no alternative stream whose redistribution could silently change that owner.
"""
import argparse
import copy
from fractions import Fraction
import json
from pathlib import Path
import shutil
import time

import numpy as np

import observation_design as od
from build_observation_data import sha, write

SCHEMA = 3
VERSION = 'paired-benign-v1'
CONDITIONS = ('halfbenign', 'stratified')
ROLES = ('fit', 'cal', 'val')
INITIAL = (0, 1, 7)
EVEN = (0, 2, 4, 6, 8)
ODD = (1, 3, 5, 7, 9)
SAMPLING = {'reserve_fraction': 0.1, 'benign_fraction': 1.0, 'attack_fraction': 0.3,
            'class_space': 'coarse', 'generator': 'PCG64', 'allocation': VERSION}


def declaration(condition):
    if condition not in CONDITIONS:
        raise od.DesignError(f'unknown paired condition {condition!r}')
    return {'schema': SCHEMA, 'name': f'{condition}10-paired-benign-2000',
            'subset_percent': None, 'num_classes': 8, 'clients': 10,
            'ownership': {'family': 'PAIRED_BENIGN', 'condition': condition},
            'sampling': copy.deepcopy(SAMPLING), 'initial_classes': list(INITIAL),
            'history': {'source': 'global_draw', 'fraction': 0.2, 'roles': [0.6, 0.2, 0.2]},
            'window_size': 2000, 'observation_intervals': 26,
            'initial_training_rounds': 3, 'final_round': 57, 'label_release_lag': 1,
            'arrivals': [{'class': c, 'onset': m, 'federation_per_window': n,
                          'presentation': 'federation_total'}
                         for c, m, n in [(2, 5, 1140), (4, 9, 220), (3, 13, 152),
                                         (5, 17, 10), (6, 21, 6)]],
            'budget_per_client': 11, 'ordinary_draws': {'audit_draw': 2, 'learning_draw': 2, 'val_draw': 1, 'region_draw': 2, 'investigation_cap': 7},
            'session_ceiling': 89, 'run_cap': 2094,
            'post_discovery_budget_per_client': 0, 'post_discovery_drain_rounds': 10,
            'adaptive_allocation': False, 'replay': False}


def validate(design):
    """Validate all behaviour-bearing fields; reject unknown or half-specified options."""
    d = copy.deepcopy(design)
    condition = d.get('ownership', {}).get('condition')
    if condition not in CONDITIONS:
        raise od.DesignError('paired ownership condition must be halfbenign or stratified')
    template = declaration(condition)
    if set(d) != set(template):
        raise od.DesignError(f'paired declaration fields differ: {sorted(set(d) ^ set(template))}')
    fixed = ('schema', 'subset_percent', 'num_classes', 'clients', 'ownership', 'sampling',
             'initial_classes', 'adaptive_allocation', 'replay', 'post_discovery_budget_per_client')
    for key in fixed:
        if d[key] != template[key]:
            raise od.DesignError(f'unsupported paired {key}: {d[key]!r}')
    if not isinstance(d['name'], str) or not d['name'] or any(c.isspace() or c == '=' for c in d['name']):
        raise od.DesignError('paired name must be a nonempty token')
    if d['name'] in od.RESERVED_NAMES:
        raise od.DesignError('paired name is reserved')
    for key in ('window_size', 'observation_intervals', 'initial_training_rounds', 'final_round',
                'label_release_lag', 'budget_per_client', 'session_ceiling', 'run_cap',
                'post_discovery_drain_rounds'):
        if type(d[key]) is not int or d[key] < (0 if key in ('label_release_lag', 'post_discovery_drain_rounds') else 1):
            raise od.DesignError(f'{key} must be an integer within its permitted range')
    if d['final_round'] < d['initial_training_rounds'] + d['observation_intervals'] + d['post_discovery_drain_rounds'] + d['label_release_lag']:
        raise od.DesignError('final_round does not cover observation, drain and release lag')
    if d['session_ceiling'] < d['budget_per_client']:
        raise od.DesignError('session ceiling is inclusive of ordinary requests')
    draws = d['ordinary_draws']
    if not isinstance(draws, dict) or set(draws) != set(template['ordinary_draws']) or any(type(n) is not int or n < 0 or n > d['budget_per_client'] for n in draws.values()):
        raise od.DesignError('ordinary_draws must name each priority allowance, within budget_per_client')
    h = d['history']
    if h != template['history']:
        raise od.DesignError('paired history must be the declared global 20 percent, split 60/20/20')
    seen = set(INITIAL)
    if not isinstance(d['arrivals'], list):
        raise od.DesignError('arrivals must be a list')
    for a in d['arrivals']:
        if not isinstance(a, dict) or set(a) != {'class', 'onset', 'federation_per_window', 'presentation'}:
            raise od.DesignError('paired arrivals require class, onset, federation_per_window and presentation')
        if type(a['class']) is not int or a['class'] not in range(8) or a['class'] in seen:
            raise od.DesignError('arrival classes must be distinct and initially unknown')
        seen.add(a['class'])
        if a['presentation'] != 'federation_total' or type(a['onset']) is not int or not 1 <= a['onset'] <= d['observation_intervals'] or type(a['federation_per_window']) is not int or a['federation_per_window'] < 1:
            raise od.DesignError('invalid paired arrival timing, count or presentation')
    if sum(a['federation_per_window'] for a in d['arrivals']) >= 5 * d['window_size']:
        raise od.DesignError('arrivals exhaust the mixed clients background capacity')
    return d


def spread(counts, clients, offset=0):
    out = np.zeros((8, 10), dtype=np.int64)
    cursor = offset % len(clients)
    for c, n in counts.items():
        q, r = divmod(int(n), len(clients))
        out[c, list(clients)] = q
        for j in range(r):
            out[c, clients[(cursor + j) % len(clients)]] += 1
        cursor = (cursor + r) % len(clients)
    return out


def distribute(counts, condition):
    if condition == 'stratified':
        return spread(counts, tuple(range(10)))
    return (spread({0: counts.get(0, 0)}, tuple(range(10))) +
            spread({c: n for c, n in counts.items() if c}, ODD))


def count_plan(source_counts, design, kind):
    d = validate(design)
    if kind not in ('arrival', 'known_only'):
        raise od.DesignError('stream kind must be arrival or known_only')
    condition = d['ownership']['condition']
    source_counts = np.asarray(source_counts, dtype=np.int64)
    eligible = source_counts - source_counts // 10
    cohort = eligible.copy()
    cohort[1:] = cohort[1:] * 3 // 10
    history = {c: int(cohort[c] // 5) for c in INITIAL}
    role_totals = {r: {} for r in ROLES}
    for c, n in history.items():
        for i, r in enumerate(ROLES):
            role_totals[r][c] = od.allocate(n, {0: 6, 1: 2, 2: 2})[i]
    roles = {r: distribute(counts, condition) for r, counts in role_totals.items()}
    holdings = distribute(dict(enumerate(cohort)), condition)
    windows = []
    for m in range(1, d['observation_intervals'] + 1):
        novel = {a['class']: a['federation_per_window'] for a in d['arrivals']
                 if kind == 'arrival' and m >= a['onset']}
        mixed = od.allocate(5 * d['window_size'] - sum(novel.values()),
                            {0: int(cohort[0]), 1: int(2 * cohort[1]), 7: int(2 * cohort[7])})
        mixed.update(novel)
        window = spread(mixed, ODD, m - 1)
        window[0, list(EVEN)] = d['window_size']
        if condition == 'stratified':
            window = spread(dict(enumerate(window.sum(axis=1))), tuple(range(10)), m - 1)
        windows.append(window)
    windows = np.asarray(windows)
    available = holdings - sum(roles.values())
    demand = windows.sum(axis=0)
    spare = available - demand
    if np.any(spare < 0):
        c, k = np.argwhere(spare < 0)[0]
        raise od.DesignError(f'{condition} {kind}: client {k}, class {c}, demand {demand[c,k]}, available {available[c,k]}')
    if any(np.any(v.sum(axis=0) == 0) for v in roles.values()):
        raise od.DesignError('a historical role is empty at a client')
    return dict(cohort=cohort, holdings=holdings, roles=roles, windows=windows,
                available=available, demand=demand, spare=spare)


def plan_pair(subtypes, seed, designs, kind):
    """Draw identities once, then assign their owners to satisfy each paired allocation."""
    if type(seed) is not int or seed < 0:
        raise od.DesignError('seed must be a nonnegative integer')
    if set(designs) != set(CONDITIONS):
        raise od.DesignError('both paired declarations are required')
    ds = {c: validate(designs[c]) for c in CONDITIONS}
    for c in CONDITIONS:
        if ds[c]['ownership']['condition'] != c:
            raise od.DesignError('condition key disagrees with its declaration')
    a, b = [dict(d) for d in ds.values()]
    for key in ('name', 'ownership'):
        a.pop(key); b.pop(key)
    if a != b:
        raise od.DesignError('paired declarations differ beyond name and ownership')
    subtypes = np.asarray(subtypes)
    if subtypes.ndim != 1 or not np.issubdtype(subtypes.dtype, np.integer) or subtypes.min() < 0 or subtypes.max() >= 34:
        raise od.DesignError('source labels must be a nonempty vector of subtype codes')
    classes = od.design_classes(subtypes, 8)
    counts = np.bincount(classes, minlength=8)
    plans = {c: count_plan(counts, ds[c], kind) for c in CONDITIONS}
    selected, reserved, global_roles = [], [], {r: [] for r in ROLES}
    global_windows = [[] for _ in range(ds['halfbenign']['observation_intervals'])]
    owned = {c: [[] for _ in range(10)] for c in CONDITIONS}
    role_ids = {c: {r: [[] for _ in range(10)] for r in ROLES} for c in CONDITIONS}
    window_ids = {c: [[[] for _ in range(10)] for _ in global_windows] for c in CONDITIONS}
    for cls in range(8):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, cls, 0])))
        ids = rng.permutation(np.flatnonzero(classes == cls))
        nr = int(counts[cls] // 10)
        reserved.append(ids[:nr])
        ids = ids[nr:nr + plans['halfbenign']['cohort'][cls]]
        selected.append(ids)
        used = {c: np.zeros(10, dtype=np.int64) for c in CONDITIONS}
        cursor = 0

        def assign(part, counts_for, targets):
            for condition in CONDITIONS:
                pos = 0
                for cid, n in enumerate(counts_for[condition]):
                    take = part[pos:pos + n]
                    owned[condition][cid].append(take)
                    if targets is not None:
                        targets[condition][cid].append(take)
                    used[condition][cid] += n
                    pos += n
                if pos != len(part):
                    raise od.DesignError('paired allocation does not conserve global identities')

        for role in ROLES:
            n = int(plans['halfbenign']['roles'][role][cls].sum())
            part = ids[cursor:cursor + n]; cursor += n
            global_roles[role].append(part)
            assign(part, {c: plans[c]['roles'][role][cls] for c in CONDITIONS},
                   {c: role_ids[c][role] for c in CONDITIONS})
        for m in range(len(global_windows)):
            n = int(plans['halfbenign']['windows'][m, cls].sum())
            part = ids[cursor:cursor + n]; cursor += n
            global_windows[m].append(part)
            assign(part, {c: plans[c]['windows'][m, cls] for c in CONDITIONS},
                   {c: window_ids[c][m] for c in CONDITIONS})
        assign(ids[cursor:], {c: plans[c]['holdings'][cls] - used[c] for c in CONDITIONS}, None)
    joined = lambda pieces: np.concatenate(pieces).astype(np.int64, copy=False)
    clients = {}
    for condition in CONDITIONS:
        clients[condition] = []
        for cid in range(10):
            ids = np.sort(joined(owned[condition][cid]))
            roles = {r: np.searchsorted(ids, joined(role_ids[condition][r][cid])) for r in ROLES}
            windows = []
            for m in range(len(global_windows)):
                # Shuffle display order after allocation, independent of source selection.
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, cid, m, 1])))
                windows.append(rng.permutation(np.searchsorted(ids, joined(window_ids[condition][m][cid]))))
            clients[condition].append(dict(source_ids=ids, y=classes[ids], roles=roles,
                                            windows=np.asarray(windows, dtype=np.int64)))
    return dict(seed=seed, kind=kind, clients=clients, counts=plans,
                selected_ids=np.sort(joined(selected)), reserved_ids=np.sort(joined(reserved)),
                global_roles={r: np.sort(joined(v)) for r, v in global_roles.items()},
                global_windows=[np.sort(joined(v)) for v in global_windows])


def paired_designs(design):
    out = {}
    for condition in CONDITIONS:
        out[condition] = copy.deepcopy(design)
        out[condition]['name'] = f'{condition}-paired-verification'
        out[condition]['ownership']['condition'] = condition
    return out


def pair_summary(plan):
    def array_hash(a):
        import hashlib
        return hashlib.sha256(np.asarray(a, dtype='<i8').tobytes()).hexdigest()
    return {'seed': plan['seed'], 'stream_kind': plan['kind'], 'allocation': VERSION,
            'selected_rows': len(plan['selected_ids']),
            'cohort_sha256': array_hash(plan['selected_ids']),
            'historical_roles': {r: array_hash(a) for r, a in plan['global_roles'].items()},
            'windows': [array_hash(a) for a in plan['global_windows']],
            'conditions': {c: {'holdings': p['holdings'].T.tolist(),
                              'minimum_unused_fraction': float(np.min(p['spare'][p['demand'] > 0] / p['available'][p['demand'] > 0]))}
                           for c, p in plan['counts'].items()}}


def initialise(dest, plan, designs, source_labels, source_inventory, export):
    """Create metadata and feature arrays. Caller fills features before sealing."""
    import build_observation_data as builder
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f'preserve existing pair: {dest}')
    dest.mkdir(parents=True)
    arrays, manifests = {}, {}
    labels = np.load(source_labels, mmap_mode='r')
    for condition in CONDITIONS:
        data = dest / condition
        data.mkdir()
        d = validate(designs[condition])
        write(data / 'building.json', {'seed': plan['seed'], 'started_unix': time.time()})
        shutil.copyfile(source_labels, data / 'source_labels.npy')
        shutil.copyfile(source_inventory, data / 'source_files.json')
        shutil.copyfile(export / 'inputs/scaler.npz', data / 'scaler.npz')
        for name in ('test_x.npy', 'test_y.npy'):
            shutil.copyfile(export / 'inputs' / name, data / name)
        np.save(data / 'reserved_ids.npy', plan['reserved_ids'])
        write(data / 'pairing.json', pair_summary(plan))
        clients = []
        arrays[condition] = []
        for cid, entry in enumerate(plan['clients'][condition]):
            ids, y, roles, windows = (entry[k] for k in ('source_ids', 'y', 'roles', 'windows'))
            np.save(data / f'source_ids{cid}.npy', ids)
            np.save(data / f'y{cid}.npy', y)
            key = 'known_only_windows' if plan['kind'] == 'known_only' else 'windows'
            np.savez(data / f'roles{cid}.npz', **roles, **{key: windows})
            arrays[condition].append(np.lib.format.open_memmap(data / f'x{cid}.npy', mode='w+',
                                      dtype=np.float32, shape=(len(ids), len(builder.X_columns))))
            clients.append({'cid': cid, 'old_training_rows': 0, 'added_training_rows': len(ids),
                            'training_rows': len(ids), 'historical_fit': len(roles['fit']),
                            'historical_cal': len(roles['cal']), 'historical_val': len(roles['val']),
                            'stream_rows': windows.size, 'partition_counts': np.bincount(y, minlength=8).tolist(),
                            'stream_counts': np.bincount(y[windows.ravel()], minlength=8).tolist()})
        manifests[condition] = {**od.flat_fields(d), 'design': d, 'seed': plan['seed'], 'clients': clients,
             'source_rows': len(labels), 'selected_source_rows': len(plan['selected_ids']),
             'features': builder.X_columns, 'ownership_path': VERSION, 'stream_kind': plan['kind'],
             'source_export_identity': json.loads((export / 'manifest.json').read_text())['identity'],
             'source_id': 'zero-based row in concatenated ordered training CSVs; source_files.json',
             'holdings': plan['counts'][condition]['holdings'].T.tolist(),
             'arrival_presentation': {str(a['class']): plan['counts'][condition]['windows'][:, a['class'], :].tolist()
                                      for a in d['arrivals']}}
    return arrays, manifests


def seal(dest, arrays, manifests, provenance):
    for condition in CONDITIONS:
        for x in arrays[condition]:
            if not np.isfinite(x).all():
                raise ValueError('non-finite paired features')
            x.flush()
        data = Path(dest) / condition
        write(data / 'feature_provenance.json', provenance)
        manifest = manifests[condition]
        manifest['files'] = {p.name: sha(p) for p in sorted(data.iterdir()) if p.name != 'building.json'}
        write(data / 'manifest.json', manifest)
        (data / 'building.json').unlink()
    write(Path(dest) / 'complete.json', {'kind': 'paired-corpus-build', 'manifests': {
        c: sha(Path(dest) / c / 'manifest.json') for c in CONDITIONS}})


def build(raw, source_cache, export, dest, seed, kind, designs=None):
    """Materialise both paired corpora in one CSV pass using the frozen scaler."""
    import pandas as pd
    import build_observation_data as builder
    from includes.mapping import class_mapping_34
    raw, cache, export = Path(raw), Path(source_cache), Path(export)
    designs = designs or {c: declaration(c) for c in CONDITIONS}
    labels = np.load(cache / 'source_labels.npy', mmap_mode='r')
    cached = json.loads((cache / 'manifest.json').read_text())
    for name in ('source_labels.npy', 'source_files.json'):
        if sha(cache / name) != cached['files'][name]:
            raise ValueError(f'cached source differs: {name}')
    export_manifest = json.loads((export / 'manifest.json').read_text())
    for name in ('scaler.npz', 'test_x.npy', 'test_y.npy'):
        if sha(export / 'inputs' / name) != export_manifest['files'][f'inputs/{name}']:
            raise ValueError(f'frozen export differs: {name}')
    plan = plan_pair(labels, seed, designs, kind)
    arrays, manifests = initialise(dest, plan, designs, cache / 'source_labels.npy', cache / 'source_files.json', export)
    inventory = json.loads((cache / 'source_files.json').read_text())
    with np.load(export / 'inputs/scaler.npz') as z:
        mean, scale = z['mean'], z['scale']
    owners, local = {}, {}
    for c in CONDITIONS:
        owners[c] = np.full(len(labels), -1, dtype=np.int8)
        local[c] = np.full(len(labels), -1, dtype=np.int32)
        for cid, item in enumerate(plan['clients'][c]):
            ids = item['source_ids']
            owners[c][ids] = cid
            local[c][ids] = np.arange(len(ids))
    offset, written = 0, 0
    for info in inventory['training']:
        path = raw / info['file']
        if sha(path) != info['sha256']:
            raise ValueError(f'training CSV differs from saved source inventory: {path}')
        start = offset
        for frame in pd.read_csv(path, usecols=builder.X_columns + ['label'], chunksize=100000):
            builder.check_memory()
            end = offset + len(frame)
            fine = frame['label'].map(class_mapping_34).to_numpy(dtype=np.uint8)
            if not np.array_equal(fine, labels[offset:end]):
                raise ValueError(f'source labels differ at offset {offset}')
            selected = np.flatnonzero(owners['halfbenign'][offset:end] >= 0)
            feats = ((frame.iloc[selected][builder.X_columns].to_numpy(dtype=np.float64) - mean) / scale).astype(np.float32)
            if not np.isfinite(feats).all():
                raise ValueError('non-finite source features')
            for c in CONDITIONS:
                cids = owners[c][offset + selected]
                for cid in np.unique(cids):
                    if cid < 0:
                        raise ValueError('paired source cohorts differ')
                    mask = cids == cid
                    arrays[c][int(cid)][local[c][offset + selected[mask]]] = feats[mask]
            written += len(selected)
            offset = end
        if offset - start != info['rows']:
            raise ValueError(f'source row count differs: {path}')
        builder.log(f'{path.name}: {written:,}/{len(plan["selected_ids"]):,} paired rows written')
    if offset != len(labels) or written != len(plan['selected_ids']):
        raise ValueError('feature materialisation is incomplete')
    seal(dest, arrays, manifests, {'kind': 'verified-training-csv', 'source_inventory_sha256': sha(cache / 'source_files.json'),
                                 'scaler_sha256': sha(export / 'inputs/scaler.npz'), 'rows_written_per_condition': written})
    return pair_summary(plan)


def verify(data, manifest, source, known_only=None):
    """Recompute row identities, all roles and windows; reject manifest-only assertions."""
    from observation_identity import IdentityError, _same_array
    data, source = Path(data), Path(source)
    try:
        d = od.check_manifest_agrees(manifest)
        kind = manifest['stream_kind']
        if known_only is not None and known_only != (kind == 'known_only'):
            raise ValueError(f'corpus contains {kind}, incompatible with requested stream')
        labels = np.load(data / 'source_labels.npy', mmap_mode='r')
        plan = plan_pair(labels, manifest['seed'], paired_designs(d), kind)
        if json.loads((data / 'pairing.json').read_text()) != pair_summary(plan):
            raise ValueError('pairing certificate differs from recomputed source sets')
        if manifest['source_rows'] != len(labels) or manifest['selected_source_rows'] != len(plan['selected_ids']):
            raise ValueError('manifest source counts differ')
        if not np.array_equal(np.load(data / 'reserved_ids.npy'), plan['reserved_ids']):
            raise ValueError('source reserve differs from declared draw')
        condition = d['ownership']['condition']
        counts = plan['counts'][condition]
        if manifest['holdings'] != counts['holdings'].T.tolist():
            raise ValueError('recorded holdings differ')
        arrivals = {str(a['class']): counts['windows'][:, a['class'], :].tolist() for a in d['arrivals']}
        if manifest['arrival_presentation'] != arrivals:
            raise ValueError('recorded arrival presentation differs')
        for cid, expected in enumerate(plan['clients'][condition]):
            for key, stem in (('source_ids', 'source_ids'), ('y', 'y')):
                if not np.array_equal(np.load(data / f'{stem}{cid}.npy'), expected[key]):
                    raise ValueError(f'client {cid}: {key} differs from seed draw')
            key = 'known_only_windows' if kind == 'known_only' else 'windows'
            with np.load(data / f'roles{cid}.npz') as z:
                if set(z.files) != set(ROLES) | {key}:
                    raise ValueError(f'client {cid}: unexpected or missing role')
                for role in ROLES:
                    if not np.array_equal(z[role], expected['roles'][role]):
                        raise ValueError(f'client {cid}: {role} differs from global role draw')
                if not np.array_equal(z[key], expected['windows']):
                    raise ValueError(f'client {cid}: windows differ from paired window draw')
            x = np.load(data / f'x{cid}.npy', mmap_mode='r')
            if x.dtype != np.float32 or x.shape != (len(expected['y']), 46) or not np.isfinite(x).all():
                raise ValueError(f'client {cid}: invalid feature array')
            recorded = manifest['clients'][cid]
            want = {'cid': cid, 'old_training_rows': 0,
                    'added_training_rows': len(expected['y']), 'training_rows': len(expected['y']),
                    'historical_fit': len(expected['roles']['fit']),
                    'historical_cal': len(expected['roles']['cal']),
                    'historical_val': len(expected['roles']['val']),
                    'stream_rows': expected['windows'].size,
                    'partition_counts': np.bincount(expected['y'], minlength=8).tolist(),
                    'stream_counts': np.bincount(expected['y'][expected['windows'].ravel()], minlength=8).tolist()}
            for field, value in want.items():
                if recorded.get(field) != value:
                    raise ValueError(f'client {cid}: recorded {field} differs from materialised roles')
        inventory = json.loads((data / 'source_files.json').read_text())
        if sum(entry['rows'] for entry in inventory['training']) != len(labels):
            raise ValueError('source inventory row counts disagree with source labels')
        provenance = json.loads((data / 'feature_provenance.json').read_text())
        if provenance.get('rows_written_per_condition') != len(plan['selected_ids']):
            raise ValueError('feature provenance row count disagrees with the selected cohort')
        with np.load(data / 'scaler.npz') as got, np.load(source / 'inputs/scaler.npz') as want:
            for key in ('mean', 'scale'):
                if not np.array_equal(got[key], want[key]):
                    raise ValueError('frozen scaler differs')
        for name in ('test_x.npy', 'test_y.npy'):
            _same_array(np.load(data / name, mmap_mode='r'), np.load(source / 'inputs' / name, mmap_mode='r'), name)
    except (ValueError, KeyError, OSError, IndexError) as exc:
        raise IdentityError(f'paired corpus verification failed: {exc}') from exc


def main():
    import build_observation_data as builder
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--source-cache', type=Path, default=builder.DEFAULT)
    ap.add_argument('--export', type=Path, default=builder.SOURCE)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--stream', choices=('arrival', 'known_only'), required=True)
    args = ap.parse_args()
    print(json.dumps(build(args.raw, args.source_cache, args.export, args.output, args.seed, args.stream), indent=2))


if __name__ == '__main__':
    main()
