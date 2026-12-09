"""Build a nested source selection, historical roles and disk-backed client arrays to a
declared condition (observation_design.py).

The existing seed-42 export supplies exact historical feature bytes and roles. Additional
rows come only from training-source CSV rows outside the historical selection. Under the
reproduction declaration (`observation_design.REPRODUCTION`) this builder reproduces the
seed-42 reference corpus byte for byte: old rows keep their export client, the additions
fold in by the same stratified ten-fold, history comes from the export tape, and the windows are drawn with
the same random-number consumption. Under any other ownership the old and additional
rows are re-owned by the declaration's shares matrix and the map from every exported
training row to its new place is recorded, so the reconciliation against the export's
bytes still holds row by row.

`plan_ownership` decides who owns which source row from labels alone. The supply
preflight (design_base_observation.py) calls the same function, so what it certifies is
what this builder then builds.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import observation_design as od
from observation_design import allocate  # noqa: F401  re-exported
from includes.mapping import X_columns, class_mapping_34

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data/export'
# The 34-class labels of the export's common test population, recovered through the
# export's own loader path by prepare_data.py and checked row for row, live beside the
# export: see `subtypes_artefact`.
DEFAULT = ROOT / 'data/corpora/stream20-seed42'


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def check_memory():
    import psutil
    if psutil.virtual_memory().available < 8 * 1024**3:
        raise MemoryError('Stopping data preparation: less than 8 GiB system memory available')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


# The historical 10 per cent selection is the anchor every seed shares. It is not a
# draw_seeds() entry, and it does not move.
HISTORICAL_SELECTION_SEED = 42


def draw_seeds(seed):
    """Every draw a seed replicate varies, derived so seed 42 reproduces the reference corpus.

    A replicate varies corpus membership, the client partition and both streams together. The draws are coupled, since the
    additions feed the three below them, so a replicate samples the whole procedure
    rather than any one of these in isolation. Draw-mode history has its own seed in
    `observation_design.history_seed` and is not part of this record.
    """
    return {'additions': 2000+seed, 'ownership': seed, 'validation': seed,
            'window_base': 1000*seed, 'known_only_window_base': 100000+1000*seed}


# The declared stream in the form the runners read: the reproduction design as (class,
# first interval, rows per client per interval) triples, derived from the declaration.
STREAM_DESIGN = {
    'window_size': od.REPRODUCTION['window_size'],
    'observation_intervals': od.REPRODUCTION['observation_intervals'],
    'initial_classes': tuple(od.REPRODUCTION['initial_classes']),
    'arrivals': od.legacy_arrivals(od.REPRODUCTION),
    'initial_training_rounds': od.REPRODUCTION['initial_training_rounds'],
    'label_release_lag': od.REPRODUCTION['label_release_lag'],
    'final_round': od.REPRODUCTION['final_round'],
}


def arriving_rows(design, cls, intervals_released):
    """Rows of `cls` in the first `intervals_released` windows of a per-holder arrival
    stream, from the `legacy_arrivals` triples. A manifest's `arrival_presentation` is
    the truth for any other presentation."""
    for c, onset, per in design['arrivals']:
        if c == cls:
            return per*max(0, intervals_released-(onset-1))
    return 0


def build_windows(y, reserved, plan, seed, num_classes):
    """The production window draw; see observation_design.build_windows."""
    return od.build_windows(y, reserved, plan, seed, num_classes)


# ------------------------------------------------------------------ source and selection
def read_source_labels(raw, dest):
    """Every training CSV's labels as 34-class codes, with the inventory the identity checks."""
    files = sorted(Path(raw).glob('*.csv'))
    assert len(files) > 20
    train_files = files[:int(len(files)*.8)]
    test_files = files[int(len(files)*.95):]
    assert not set(train_files) & set(test_files)
    pieces, inventory = [], []
    for i, path in enumerate(train_files):
        check_memory()
        chunks = []
        for df in pd.read_csv(path, usecols=['label'], chunksize=100000):
            mapped = df['label'].map(class_mapping_34)
            if mapped.isna().any():
                raise ValueError(f'unknown source label: {path}')
            chunks.append(mapped.to_numpy(dtype=np.uint8))
        labels = np.concatenate(chunks)
        pieces.append(labels)
        inventory.append({'file': path.name, 'rows': len(labels), 'bytes': path.stat().st_size,
                          'sha256': sha(path)})
        log(f'labels {i+1}/{len(train_files)}: {path.name}, {len(labels):,} rows')
    labels = np.concatenate(pieces)
    np.save(dest / 'source_labels.npy', labels)
    # The unused middle is recorded too, so the file-count boundaries can be checked
    # independently of this code. Training is files[:floor(.8N)], test is files[floor(.95N):].
    write(dest / 'source_files.json', {'all_files': [p.name for p in files], 'training': inventory,
                                       'test_files': [p.name for p in test_files]})
    return labels, train_files, inventory


def select_source(labels, seed, subset_percent):
    """The nested selection: the historical 10 per cent in its exact old order, then the
    additions that bring the selection to `subset_percent`, stratified by subtype."""
    indices = np.arange(len(labels), dtype=np.int64)
    draws = draw_seeds(seed)
    # Reproduce the historical 10% selection in its exact order, before selecting any
    # additions. This draw stays at 42 for every seed; the historical_identity check and
    # the exported feature bytes depend on it.
    old, remainder = train_test_split(indices, test_size=.9, stratify=labels,
                                      random_state=HISTORICAL_SELECTION_SEED)
    extra_count = int(len(labels)*(subset_percent/100)) - len(old)
    if extra_count <= 0:
        raise od.DesignError(f'{subset_percent} per cent adds nothing to the historical selection')
    extra, _ = train_test_split(remainder, train_size=extra_count, random_state=draws['additions'],
                                stratify=labels[remainder])
    assert not np.intersect1d(old, extra).size
    return old, extra, draws


def load_export(source):
    """The export's tape, scaler, per-client identities and manifest, verified against its
    recorded hashes."""
    source = Path(source)
    inputs = source / 'inputs'
    manifest = json.loads((source / 'manifest.json').read_text())

    def verify(name):
        assert sha(inputs / name) == manifest['files'][f'inputs/{name}'], name
    verify('tape.json')
    verify('scaler.npz')
    tape = json.loads((inputs / 'tape.json').read_text())
    with np.load(inputs / 'scaler.npz') as z:
        mean, scale = z['mean'].copy(), z['scale'].copy()
    identities = []
    for cid in range(od.TAPE_CLIENTS):
        for name in (f'ids{cid}.npz', f'y{cid}.npy', f'x{cid}.npy'):
            verify(name)
        with np.load(inputs / f'ids{cid}.npz') as z:
            identities.append({k: z[k].copy() for k in ('position', 'subtype', 'original_validation')})
    return {'root': source, 'inputs': inputs, 'manifest': manifest, 'tape': tape, 'mean': mean, 'scale': scale,
            'identities': identities, 'verify': verify}


# ------------------------------------------------------------------ ownership
def plan_ownership(design, labels, old, extra, identities, draws):
    """Who owns which source row, from labels alone.

    Returns per client the source ids in array order (the exported historical rows first,
    then the additions) and the length of that historical prefix, the excluded validation
    ids, and under re-ownership the map from every exported training row to its new
    place. The builder materialises exactly this; the supply preflight certifies exactly
    this. Under `export` ownership the additions are folded by the export's stratified
    ten-fold.
    """
    K = design['clients']
    to_design = lambda subtypes: od.design_classes(subtypes, design['num_classes'])  # noqa: E731
    original_validation = [old[ident['original_validation']] for ident in identities]
    if od.reproduces_export_ownership(design):
        clients, extra_validation = [], []
        folds = StratifiedKFold(n_splits=od.TAPE_CLIENTS, shuffle=True, random_state=draws['ownership'])
        for cid, (_, held) in enumerate(folds.split(extra, labels[extra])):
            additions = extra[held]
            additions, validation = train_test_split(additions, test_size=.1, random_state=draws['validation'],
                                                     stratify=labels[additions])
            extra_validation.append(validation)
            positions = identities[cid]['position']
            assert np.array_equal(labels[old[positions]], identities[cid]['subtype'])
            clients.append({'source_ids': np.concatenate((old[positions], additions)), 'nold': len(positions),
                            'validation_ids': np.concatenate((original_validation[cid], validation))})
        return {'path': 'export', 'clients': clients, 'original_validation_ids': np.concatenate(original_validation),
                'additional_validation_ids': np.concatenate(extra_validation), 'old_row_map': None}
    old_training = [old[ident['position']] for ident in identities]
    extra_train, extra_validation = train_test_split(extra, test_size=.1, random_state=draws['validation'],
                                                     stratify=labels[extra])
    pool = np.concatenate(old_training + [extra_train])
    assert len(np.unique(pool)) == len(pool)
    owner = od.assign_owners(to_design(labels[pool]), od.shares_matrix(design), draws['ownership'], order=pool)
    assert (owner >= 0).all()
    export_of = np.full(len(labels), -1, dtype=np.int8)
    pos_of = np.full(len(labels), -1, dtype=np.int32)
    for e, ids in enumerate(old_training):
        export_of[ids] = e
        pos_of[ids] = np.arange(len(ids), dtype=np.int32)
    clients, old_map = [], {k: [] for k in ('export_cid', 'export_position', 'source_id', 'new_cid', 'new_position')}
    for cid in range(K):
        mine = pool[owner == cid]
        is_old = export_of[mine] >= 0
        old_part, extra_part = np.sort(mine[is_old]), np.sort(mine[~is_old])
        clients.append({'source_ids': np.concatenate((old_part, extra_part)), 'nold': len(old_part), 'validation_ids': None})
        old_map['export_cid'].append(export_of[old_part].astype(np.int16))
        old_map['export_position'].append(pos_of[old_part])
        old_map['source_id'].append(old_part.astype(np.int64))
        old_map['new_cid'].append(np.full(len(old_part), cid, dtype=np.int16))
        old_map['new_position'].append(np.arange(len(old_part), dtype=np.int32))
    old_row_map = {k: np.concatenate(v) for k, v in old_map.items()}
    n_old_total = sum(len(ids) for ids in old_training)
    assert len(old_row_map['source_id']) == n_old_total == len(np.unique(old_row_map['source_id']))
    return {'path': 'reowned', 'clients': clients, 'original_validation_ids': np.concatenate(original_validation),
            'additional_validation_ids': extra_validation, 'old_row_map': old_row_map}


def subtypes_artefact(export_root):
    """Where the recovered 34-class test labels live: beside the export, named after it."""
    export_root = Path(export_root)
    return export_root.with_name(export_root.name + '-test-subtypes')


REQUIRED_SUBTYPE_CHECKS = ('rows_equal', 'coarse_mapping_of_subtype_equals_test_y', 'captured_label_equals_test_y',
                           'loader_rows_equal', 'loader_features_bit_exact', 'loader_labels_equal_test_y')


def verify_subtypes_artefact(export_root, export_manifest):
    """The recovered-label artefact, read from disk and held to its own provenance and to
    the export it was proved against. Returns what a corpus and the identity bind:
    the artefact's digests and mapping. Raises DesignError otherwise."""
    artefact = subtypes_artefact(export_root)
    prov_path = artefact / 'provenance.json'
    if not prov_path.is_file() or not (artefact / 'test_y34.npy').is_file():
        raise od.DesignError(f'{artefact} holds no recovered test subtypes; run prepare_data.py')
    prov = json.loads(prov_path.read_text())
    checks = prov.get('checks') or {}
    failed = [k for k in REQUIRED_SUBTYPE_CHECKS if checks.get(k) is not True]
    if failed:
        raise od.DesignError(f'the recovered test subtypes lack a passing check: {failed}')
    if prov.get('test_x_sha256') != export_manifest['files']['inputs/test_x.npy']:
        raise od.DesignError('the recovered test subtypes were proved against another test population')
    if prov.get('test_y_sha256') != export_manifest['files']['inputs/test_y.npy']:
        raise od.DesignError('the recovered test subtypes were proved against other test labels')
    digest = sha(artefact / 'test_y34.npy')
    if digest != (prov.get('files') or {}).get('test_y34.npy'):
        raise od.DesignError('test_y34.npy differs from its recorded hash')
    mapping = prov.get('label_mapping') or {}
    if mapping.get('coarse') != 'includes.mapping.class_mapping_8' or mapping.get('fine') != 'includes.mapping.class_mapping_34':
        raise od.DesignError('the recovered test subtypes declare another label mapping')
    y34 = np.load(artefact / 'test_y34.npy', mmap_mode='r')
    n_test = len(np.load(Path(export_root) / 'inputs/test_y.npy', mmap_mode='r'))
    if y34.ndim != 1 or len(y34) != n_test or not np.issubdtype(y34.dtype, np.integer):
        raise od.DesignError('test_y34.npy is not one integer label per exported test row')
    if y34.size and (int(y34.min()) < 0 or int(y34.max()) > 33):
        raise od.DesignError('test_y34.npy holds a value outside the 34 subtypes')
    return {'artefact': artefact.name, 'test_y34_sha256': digest, 'provenance_sha256': sha(prov_path),
            'label_mapping': dict(mapping)}


def test_labels_for(design, export):
    """Where the corpus's `test_y.npy` points: the export's eight-class labels, or the
    recovered subtypes when the design is at thirty-four classes."""
    if design['num_classes'] == 8:
        return (export['inputs'] / 'test_y.npy').resolve(), None
    bound = verify_subtypes_artefact(export['root'], export['manifest'])
    return (subtypes_artefact(export['root']) / 'test_y34.npy').resolve(), bound


def history_role_sizes(design, export, client_y, cid):
    """`(fit, cal, val)` rows one client's historical roles hold, whichever source they
    come from. The tape's are counted; the draw's are the declared split of the holdings.

    The sufficiency check in `plan_corpus` reads one number per role from either source,
    the tape's included.
    """
    if od.uses_tape_history(design):
        entry = export['tape']['client'][cid]
        return tuple(len(entry[k]) for k in ('fit', 'cal', 'val'))
    holdings = {c: int(np.count_nonzero(client_y == c)) for c in design['initial_classes']}
    counts = od.history_counts(design, holdings)
    return tuple(sum(counts[c][i] for c in design['initial_classes']) for i in range(3))


def history_by_class(design, export, client_y, cid):
    """Rows the historical roles take from each class at one client: the tape's roles
    counted in the design's class space, or the declared draw's counts."""
    if od.uses_tape_history(design):
        entry = export['tape']['client'][cid]
        roles = np.concatenate([np.asarray(entry[k], dtype=np.int64) for k in ('fit', 'cal', 'val')])
        counts = np.bincount(np.asarray(client_y)[roles], minlength=design['num_classes'])
        return {int(c): int(counts[c]) for c in range(design['num_classes']) if counts[c]}
    holdings = {c: int(np.count_nonzero(client_y == c)) for c in design['initial_classes']}
    return {c: sum(parts) for c, parts in od.history_counts(design, holdings).items()}


def plan_corpus(design, labels, seed, export):
    """Everything a corpus is, from labels alone: the nested selection, ownership, every
    client's holdings, background weights and history counts, the arrival presentation
    and the complete supply check of both streams. The builder runs this before it
    creates a single client array, and the supply preflight runs exactly this.

    Raises DesignError on the first shortfall, naming client, class, stream, demand and
    availability.
    """
    design = od.validate(design)
    old, extra, draws = select_source(labels, seed, design['subset_percent'])
    plan = plan_ownership(design, labels, old, extra, export['identities'], draws)
    n, K = design['num_classes'], design['clients']
    holdings = np.zeros((n, K), dtype=np.int64)
    weights, history = [], []
    for cid, entry in enumerate(plan['clients']):
        y = od.design_classes(labels[entry['source_ids']], n)
        holdings[:, cid] = np.bincount(y, minlength=n)
        weights.append({c: int(np.count_nonzero(y[:entry['nold']] == c)) for c in design['initial_classes']})
        history.append(history_by_class(design, export, y, cid))
        # A client with no calibration rows never gets detector version 0: `client.py`
        # skips creating it, and the client then writes a monitoring report every round
        # whose coverage defaults to 1.0 from a detector that does not exist. Checked here, in the planner both the builder and the supply preflight
        # run, so a certificate and a build agree about it, for tape and drawn history
        # alike; the draw's own refusal inside `draw_history` is a second check.
        sizes = history_role_sizes(design, export, y, cid)
        if min(sizes) < 1:
            raise od.DesignError(
                f'design {design["name"]} seed {seed} is infeasible: client {cid} realises '
                f'{dict(zip(("fit", "cal", "val"), sizes))} historical rows under '
                f'{design["history"]}; a role with no row leaves the client without a '
                f'detector version and its monitoring reports unmeasured')
    arrivals = od.arrival_counts(design, holdings)
    report = od.supply_check(design, holdings, weights, history, arrivals)
    if report['unheld_arrivals']:
        # Named before the per-client shortfalls, and on its own, because there are none to
        # find: a class nobody holds demands nothing of anybody.
        raise od.DesignError(
            f"design {design['name']} seed {seed} is infeasible: "
            f"no client holds a row of arriving class{'es' if len(report['unheld_arrivals']) > 1 else ''} "
            f"{report['unheld_arrivals']}, so the class would never arrive")
    if not report['feasible']:
        first = next((c, s) for c in report['clients'] for s in c['shortfalls'])
        cid, short = first[0]['cid'], first[1]
        detail = (f"class {short['class']}: demand {short['demand']}, available {short['available']}"
                  if 'class' in short else short['error'])
        raise od.DesignError(f"design {design['name']} seed {seed} is infeasible: client {cid}, "
                             f"{short['stream']} stream, {detail}")
    supply = {'holdings': holdings, 'weights': weights, 'history': history, 'arrivals': arrivals, 'report': report}
    return plan, old, extra, draws, supply


# ------------------------------------------------------------------ the build
def build(raw, dest, seed=42, design=None, source=None):
    design = od.validate(od.REPRODUCTION if design is None else design)
    if design['schema'] == 3:
        raise od.DesignError('schema 3 requires paired_benign.py to build both conditions together')
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f'{dest}: preserve existing output; choose a new directory')
    dest.mkdir(parents=True)
    write(dest / 'building.json', {'started_unix': time.time(), 'source': str(raw), 'seed': seed,
                                   'design': design['name']})
    n_classes, K = design['num_classes'], design['clients']
    labels, train_files, inventory = read_source_labels(raw, dest)
    export = load_export(SOURCE if source is None else source)
    # The complete plan and supply check, from labels alone, before any client array exists.
    # An infeasible declaration stops here with its first shortfall named.
    plan, old, extra, draws, supply = plan_corpus(design, labels, seed, export)
    np.save(dest / 'old_source_order.npy', old)
    np.save(dest / 'extra_source_order.npy', extra)
    log(f'nested source: {len(old):,} original + {len(extra):,} additional = {len(old)+len(extra):,} '
        f'({design["subset_percent"]} per cent); supply certified for every client and stream')
    check_memory()
    np.savez(dest / 'scaler.npz', mean=export['mean'], scale=export['scale'])
    reproduce = plan['path'] == 'export'
    tape_history = od.uses_tape_history(design)
    owner = np.full(len(labels), -1, dtype=np.int8)
    local = np.full(len(labels), -1, dtype=np.int32)

    # ---- pass 1: the label arrays and the exported historical feature bytes
    arrays, clients_y = [], []
    for cid, entry in enumerate(plan['clients']):
        all_ids, nold = entry['source_ids'], entry['nold']
        assert np.all(owner[all_ids] == -1), 'duplicate ownership'
        owner[all_ids] = cid
        local[all_ids] = np.arange(len(all_ids), dtype=np.int32)
        x = np.lib.format.open_memmap(dest / f'x{cid}.npy', mode='w+', dtype=np.float32,
                                      shape=(len(all_ids), len(X_columns)))
        y = od.design_classes(labels[all_ids], n_classes)
        np.save(dest / f'y{cid}.npy', y)
        np.save(dest / f'source_ids{cid}.npy', all_ids)
        if reproduce:
            yold = np.load(export['inputs'] / f'y{cid}.npy')
            assert len(yold) == nold and np.array_equal(yold, od.coarse_lookup()[labels[all_ids[:nold]]])
            x[:nold] = np.load(export['inputs'] / f'x{cid}.npy', mmap_mode='r')
            np.save(dest / f'validation_ids{cid}.npy', entry['validation_ids'])
        else:
            m = plan['old_row_map']
            mine = np.flatnonzero(m['new_cid'] == cid)
            for e in range(od.TAPE_CLIENTS):
                here = mine[m['export_cid'][mine] == e]
                if not len(here):
                    continue
                positions = m['export_position'][here]
                order = np.argsort(positions, kind='stable')
                x_export = np.load(export['inputs'] / f'x{e}.npy', mmap_mode='r')
                x[m['new_position'][here][order]] = x_export[positions[order]]
        arrays.append(x); clients_y.append(y)
        log(f'client {cid}: {len(all_ids):,} rows, {nold:,} of them exported historical rows')
    if plan['old_row_map'] is not None:
        np.savez(dest / 'old_row_map.npz', **plan['old_row_map'])
        np.save(dest / 'original_validation_ids.npy', plan['original_validation_ids'])
    np.save(dest / 'additional_validation_ids.npy', plan['additional_validation_ids'])
    holdings, arrivals = supply['holdings'], supply['arrivals']
    for cid, y in enumerate(clients_y):
        assert np.array_equal(np.bincount(y, minlength=n_classes), holdings[:, cid]), 'materialised holdings differ from the plan'

    # ---- pass 2: history, streams, roles
    clients = []
    for cid, entry in enumerate(plan['clients']):
        y, nold = clients_y[cid], entry['nold']
        if tape_history:
            tape_entry = export['tape']['client'][cid]
            assert tape_entry['cid'] == cid
            fit, cal, val = [np.array(tape_entry[k], dtype=np.int64) for k in ('fit', 'cal', 'val')]
        else:
            fit, cal, val = od.draw_history(design, y, od.history_seed(seed, cid))
        reserved = np.concatenate((fit, cal, val))
        weights = supply['weights'][cid]
        assert weights == {c: int(np.count_nonzero(y[:nold] == c)) for c in design['initial_classes']}
        per_client = {c: arr[:, cid] for c, arr in arrivals.items()}
        windows = od.build_windows(y, reserved, od.window_plan(design, weights, per_client, known_only=False),
                                   draws['window_base']+cid, n_classes)
        known = od.build_windows(y, reserved, od.window_plan(design, weights, per_client, known_only=True),
                                 draws['known_only_window_base']+cid, n_classes)
        np.savez(dest / f'roles{cid}.npz', fit=fit, cal=cal, val=val, windows=windows, known_only_windows=known)
        clients.append({'cid': cid, 'old_training_rows': int(nold), 'added_training_rows': int(len(y)-nold),
                        'training_rows': int(len(y)), 'historical_fit': len(fit),
                        'historical_cal': len(cal), 'historical_val': len(val),
                        'stream_rows': int(windows.size),
                        'stream_counts': np.bincount(y[windows.ravel()], minlength=n_classes).tolist(),
                        'partition_counts': holdings[:, cid].tolist(),
                        'background_weights': {str(c): n for c, n in weights.items()}})
        # Only new rows need feature reconstruction. Old feature bytes stay exact.
        owner[entry['source_ids'][:nold]] = -1
        log(f'client {cid}: {windows.size:,} unique events; history {len(reserved):,} rows '
            f'({"tape" if tape_history else "drawn"})')

    # ---- pass 3: the additional rows' features, streamed from the source CSVs
    expected_new = sum(c['added_training_rows'] for c in clients)
    written, offset = 0, 0
    for i, (path, info) in enumerate(zip(train_files, inventory)):
        start = offset
        for frame in pd.read_csv(path, usecols=X_columns+['label'], chunksize=100000):
            check_memory()
            end = offset + len(frame)
            cids = owner[offset:end]
            selected = np.flatnonzero(cids >= 0)
            if len(selected):
                subtypes = frame['label'].map(class_mapping_34).to_numpy(dtype=np.uint8)
                assert np.array_equal(subtypes, labels[offset:end])
                feats = frame.iloc[selected][X_columns].to_numpy(dtype=np.float64)
                feats = ((feats-export['mean'])/export['scale']).astype(np.float32)
                if not np.isfinite(feats).all():
                    raise ValueError('non-finite source features')
                selected_clients = cids[selected]
                for cid in np.unique(selected_clients):
                    mask = selected_clients == cid
                    arrays[int(cid)][local[offset+selected[mask]]] = feats[mask]
                written += len(selected)
            offset = end
        assert offset-start == info['rows']
        log(f'features {i+1}/{len(train_files)}: {written:,}/{expected_new:,} additional rows written')
    assert written == expected_new
    for x in arrays:
        x.flush()
    export['verify']('test_x.npy'); export['verify']('test_y.npy')
    (dest / 'test_x.npy').symlink_to((export['inputs'] / 'test_x.npy').resolve())
    test_y_target, test_labels = test_labels_for(design, export)
    (dest / 'test_y.npy').symlink_to(test_y_target)
    del arrays, owner, local
    files_out = {p.name: sha(p) for p in sorted(dest.iterdir())
                 if p.suffix in ('.npy', '.npz', '.json') and p.name != 'building.json'}
    manifest = {**od.flat_fields(design), 'design': design, 'seed': seed,
                'source_rows': len(labels), 'selected_source_rows': len(old)+len(extra), 'clients': clients,
                'features': X_columns, 'source_export_identity': export['manifest']['identity'],
                'holdings': holdings.T.tolist(),
                'arrival_presentation': {str(c): arr.tolist() for c, arr in arrivals.items()},
                'test_labels': test_labels,
                'source_id': 'zero-based row in concatenated ordered training CSVs; offsets in source_files.json',
                'draw_seeds': draw_seeds(seed), 'historical_selection_seed': HISTORICAL_SELECTION_SEED,
                'history_seeds': None if tape_history else [od.history_seed(seed, cid) for cid in range(K)],
                'ownership_path': plan['path'],
                'checks': {'nested_selection': True, 'historical_identity': reproduce,
                           'old_row_map': plan['old_row_map'] is not None,
                           'old_feature_bytes_preserved': True, 'unique_windows': True,
                           'known_only_supply': True, 'common_test_unchanged': True},
                'files': files_out}
    write(dest / 'manifest.json', manifest)
    (dest / 'building.json').unlink()
    log(f'COMPLETE {dest}; manifest sha256={sha(dest / "manifest.json")}')


def default_output(design, seed):
    d = od.validate(od.REPRODUCTION if design is None else design)
    reproduction_like = (od.reproduces_export_ownership(d) and d['num_classes'] == 8
                         and od.legacy_arrivals(d) == od.legacy_arrivals(od.REPRODUCTION)
                         and d['observation_intervals'] == od.REPRODUCTION['observation_intervals'])
    stem = f'stream{d["subset_percent"]}' if reproduction_like else d['name']
    return DEFAULT.parent / f'{stem}-seed{seed}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', type=Path, default=ROOT / 'data/CICIoT2023')
    ap.add_argument('--output', type=Path, default=None)
    ap.add_argument('--design', type=Path, default=None,
                    help='the declared condition (observation_design schema 2); default: the reproduction')
    ap.add_argument('--seed', type=int, default=42,
                    help='varies the additional-row draw, the client partition and both streams; '
                         'the historical 10 per cent selection stays fixed')
    a = ap.parse_args()
    chosen = od.load(a.design) if a.design else None
    build(a.raw, a.output or default_output(chosen, a.seed), a.seed, chosen)
