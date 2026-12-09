"""Build a miniature historical export and observation corpus that the real runners accept.

The corpus is small enough to run in seconds and complete enough to pass the whole
eight-step entry sequence: the recomputed export anchor, every recorded file hash, the
historical reconciliation against the export's own bytes, the role and window design, the
seed role rule, and the calibration scope. It is built through the production builder's
own selection (`select_source`), ownership planner (`plan_ownership`), supply check and
the shared design module, so the nested selection, the allocator, the arrival schedule
and the disjointness rules under test are the ones production runs use, on both
ownership paths and under both history rules.

A shared-core check imports individual functions and never enters a runner. A runner's
entry sequence, its logging, its execution backend, its aggregation and the artefacts it
leaves behind are exercised only by running it, and this corpus is what it runs on.

    from observation_fixture import build_fixture
    fixture = build_fixture(Path(tmp))
    run_observation_chronological.run(fixture.data, out, seed=fixture.seed, workers=1)

Nothing here is a scientific population. Its rows are drawn from a generator, and no
number produced on it means anything beyond "the code ran and agreed with itself".

The synthetic source mirrors the real one's shape: one label vector over source rows, a
historical 10 per cent selected by `select_source` at the anchor seed and split over ten
export clients with their excluded original-validation rows, and additions that every seed
draws for itself from the remainder. Features are a deterministic function of the source
row, so the export's historical bytes and a corpus's added rows come from one table.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import build_observation_data as builder
import observation_design as od
from build_observation_data import sha, write

ROOT = Path(__file__).resolve().parent
PRODUCTION_EXPORT = builder.SOURCE
# The run configuration a fixture export carries: the production export's
# `inputs/source/config.yaml` with its data path and output directory neutral, which
# `observation_protocol.configuration` overwrites in every run. Tracked, so a fixture
# builds without the production export.
FIXTURE_CONFIG = builder.ROOT/'fixtures'/'export_config.yaml'

# Small, and shaped like the production design rather than a scaled copy of it: three
# initially known classes, two arrivals at different onsets, a release lag and a drain.
# Forty per cent, so that the additions leave each client enough rows for six 600-row
# windows beside its history.
FIXTURE_DESIGN = {
    'schema': 2,
    'name': 'fixture-stratified10',
    'subset_percent': 40,
    'num_classes': 8,
    'clients': 10,
    'ownership': {'family': 'STRATIFIED'},
    'initial_classes': [0, 1, 7],
    'history': {'source': 'tape'},
    'window_size': 600,
    'observation_intervals': 6,
    'arrivals': [{'class': 2, 'onset': 2, 'per_client_per_window': 60, 'presentation': 'per_holder'},
                 {'class': 4, 'onset': 4, 'per_client_per_window': 20, 'presentation': 'per_holder'}],
    'initial_training_rounds': 1,
    'label_release_lag': 1,
    'final_round': 9,
    # Observation ends at 1 + 6; the two rounds after it are the drain and the last fit,
    # so the drain has to fit inside them with the release lag, as the design requires.
    'post_discovery_drain_rounds': 1,
    'budget_per_client': 200,
    'post_discovery_budget_per_client': 1200,
}
CLIENTS = 10
FEATURES = 46
SOURCE_ROWS = 201_000   # the historical 10 per cent is 20,100 rows: 2,000 training and 10 excluded per client
OLD_ROWS = 2000         # the historical region per export client, reconciled byte for byte
ORIGINAL_VALIDATION = 10   # excluded rows per export client, as the real export records
HIST = {'fit': 1000, 'cal': 200, 'val': 200}
TEST_ROWS = 800
SOURCE_CSV_FILES = 20   # so floor(0.8N)=16 training and floor(0.95N)=19 leaves one test file
# The class mix of the synthetic source, in dataset classes: a DDoS-heavy background,
# arrivals and held-out classes present in every selection.
CLASS_MIX = np.array([.15, .45, .06, .03, .03, .015, .015, .25])
SOURCE_SEED = 20260920

# The same mix at thirty-four, each coarse group's share split evenly over its subtypes.
# Evenly rather than in the real proportions: at this scale the real ones leave the rarest
# DDoS subtype about sixty rows in the whole source, which no client could hold a window
# of. What the fixture needs from a 34-class source is that every subtype is really there
# and an arriving one has rows to arrive, not that its shares resemble CICIoT2023's.
def _fine_mix():
    coarse = od.coarse_lookup()
    mix = np.zeros(34)
    for group in range(8):
        subtypes = np.flatnonzero(coarse == group)
        mix[subtypes] = CLASS_MIX[group]/len(subtypes)
    return mix


FINE_CLASS_MIX = _fine_mix()

# The 34-class fixture design, declared here so the tests and the preflight enter the same
# one. It is FIXTURE_DESIGN's shape in subtype space: the tape's initial set is the inverse
# image of {0, 1, 7}, which is seventeen subtypes, and the two arrivals are one Mirai and
# one Spoofing subtype. Their per-window counts are smaller because a subtype holds a
# fraction of its group's rows: at 20 and 10 per client per window the declared windows fit
# inside what the source supplies, which the supply check confirms at build time.
FINE_DESIGN = {**json.loads(json.dumps(FIXTURE_DESIGN)),
               'name': 'fixture-fine34',
               'num_classes': 34,
               # Sixty per cent: a window's background is spread over seventeen initial
               # subtypes instead of three classes. At forty per cent the tightest of them
               # clears its demand by seven or eight rows at seeds 42 to 47; at sixty the
               # margin is a hundred and twenty.
               'subset_percent': 60,
               'initial_classes': sorted(od.tape_initial_set(34)),
               'arrivals': [{'class': 17, 'onset': 2, 'per_client_per_window': 20, 'presentation': 'per_holder'},
                            {'class': 25, 'onset': 4, 'per_client_per_window': 10, 'presentation': 'per_holder'}]}


def _subtype_of():
    """The production builder reads 34-class subtype codes from the source and maps them
    into the design's class space. An eight-class fixture draws eight-class labels, so it
    writes each one as that class's first subtype, and the mapping back is exact. A
    34-class fixture draws the subtypes themselves; see `source_table`."""
    from includes.mapping import class_mapping_8
    return np.array([min(c for c in range(34) if class_mapping_8[c] == g) for g in range(8)], dtype=np.int64)


@dataclass
class Fixture:
    root: Path
    export: Path
    data: Path
    seed: int
    design: dict
    declaration: dict = None

    @property
    def manifest(self):
        return json.loads((self.data/'manifest.json').read_text())


def source_table(num_classes=8):
    """The synthetic source: subtype labels and features for every source row, from one
    generator, so every export and corpus reads the same table.

    At eight the draw is over the eight coarse classes and each becomes that class's first
    subtype. At thirty-four the draw is over the subtypes themselves, because a source with
    eight subtypes in it cannot supply a 34-class design: twenty-six of the classes have no
    row, and an arrival declared on one of them presents nothing while the corpus builds
    and every run reports zero. The class count is the design's, so which table a fixture
    reads follows from what it declares rather than from an argument a caller can forget.
    """
    if num_classes not in (8, 34):
        raise ValueError(f'the fixture source is drawn at 8 or 34 classes, not {num_classes}')
    rng = np.random.default_rng(SOURCE_SEED)
    if num_classes == 8:
        classes = rng.choice(8, size=SOURCE_ROWS, p=CLASS_MIX)
        centres = rng.normal(scale=3.0, size=(8, FEATURES))
        features = (centres[classes] + rng.normal(scale=0.4, size=(SOURCE_ROWS, FEATURES))).astype(np.float32)
        return _subtype_of()[classes], features
    subtypes = rng.choice(34, size=SOURCE_ROWS, p=FINE_CLASS_MIX)
    centres = rng.normal(scale=3.0, size=(34, FEATURES))
    features = (centres[subtypes] + rng.normal(scale=0.4, size=(SOURCE_ROWS, FEATURES))).astype(np.float32)
    return subtypes.astype(np.int64), features


def _test_population(rng, num_classes=8):
    """The common evaluation population, every class represented so no recall is undefined.

    Returns the features, the eight-class labels the export writes as `test_y.npy`, and the
    subtypes the recovered-label artefact beside it carries. At eight the subtype of a row
    is its class's first subtype, as everywhere else in the eight-class fixture; at
    thirty-four the draw is over the subtypes and the eight-class labels are their coarse
    image, which is the relation `prepare_data.py` checks on the real export."""
    if num_classes == 8:
        ty = np.tile(np.arange(8, dtype=np.int64), TEST_ROWS//8)
        centres = rng.normal(scale=3.0, size=(8, FEATURES))
        tx = (centres[ty] + rng.normal(scale=0.4, size=(len(ty), FEATURES))).astype(np.float32)
        return tx, ty, _subtype_of()[ty]
    ty34 = np.tile(np.arange(34, dtype=np.int64), TEST_ROWS//34)
    centres = rng.normal(scale=3.0, size=(34, FEATURES))
    tx = (centres[ty34] + rng.normal(scale=0.4, size=(len(ty34), FEATURES))).astype(np.float32)
    return tx, od.coarse_lookup()[ty34], ty34


# The production config, with only the detector's sample-size floors scaled to a corpus
# this small. Everything else is the production file, so the structure the runners read is
# the structure they read in a real run. These are the counts below which the region
# machinery records no statistic at all, and at 60-row windows the production values leave
# a calibration run with nothing to calibrate on.
DETECTOR_FLOORS = {'min_region': 5, 'null_windows': 3, 'min_version_samples': 5,
                   'min_consistent': 3, 'region_cal_target': 5, 'min_region_audit': 3,
                   'learning_rounds': 1, 'confirmation_window_rounds': 1,
                   'update_check_interval': 1, 'pool_factor': 1}
# The regional tests' supports and resolution at the same scale: the production values need
# more calibration rows per region than a fixture client holds in half B.
EVIDENCE_FLOORS = {'rate_min_support': 5, 'mmd_min_support': 10, 'mmd_min_window': 5,
                   'mmd_cap': 60, 'mmd_permutations': 199}


def _write_fixture_config(source, dest):
    import yaml
    cfg = yaml.safe_load(Path(source).read_text())
    for key, value in DETECTOR_FLOORS.items():
        if key in cfg['annotation']:
            cfg['annotation'][key] = value
    cfg['annotation']['evidence'] = dict(EVIDENCE_FLOORS)
    Path(dest).write_text(yaml.safe_dump(cfg, sort_keys=False))


def build_export(root, seed, config_source=None, num_classes=8):
    """A historical export with the files `export_anchor` recomputes its identity from,
    plus the recovered-subtype artefact beside it that a 34-class design binds.

    `num_classes` chooses the source table, not the export's own labels: the export writes
    eight-class labels whichever it is, exactly as the real one does, and carries the
    subtype of every historical row in `ids{cid}.npz`. What it changes is how many distinct
    subtypes those are, and therefore whether a 34-class corpus built against this export
    has rows of the classes it declares."""
    export = Path(root)/'export'
    (export/'inputs/source').mkdir(parents=True)
    labels, features = source_table(num_classes)
    old, _, _ = builder.select_source(labels, seed, FIXTURE_DESIGN['subset_percent'])
    per_client = OLD_ROWS + ORIGINAL_VALIDATION
    assert len(old) >= CLIENTS*per_client, 'the synthetic source is too small for the export'
    tape = {'client': [], 'clients': CLIENTS, 'features': FEATURES, 'seed': seed,
            'initial_classes': list(FIXTURE_DESIGN['initial_classes']),
            'source': 'observation_fixture', 'source_classes': int(num_classes)}
    coarse = od.coarse_lookup()
    for cid in range(CLIENTS):
        base = cid*per_client
        positions = base + np.arange(OLD_ROWS, dtype=np.int64)
        subtype = labels[old[positions]]
        y = coarse[subtype]
        np.save(export/f'inputs/x{cid}.npy', features[old[positions]])
        np.save(export/f'inputs/y{cid}.npy', y.astype(np.int64))
        # Historical roles, disjoint, inside the historical region and drawn only from
        # the initially known classes, as the production tape's own role counts are. A
        # historical fitting row of an unconfirmed class has no neuron under the
        # confirmed-class head, and the run would stop on it rather than train it as something else.
        eligible = np.flatnonzero(np.isin(y, FIXTURE_DESIGN['initial_classes']))
        order = eligible[np.random.default_rng(seed*3000+cid).permutation(len(eligible))]
        assert len(order) >= sum(HIST.values()), 'the historical region holds too few known rows'
        at = 0
        roles = {}
        for name, n in HIST.items():
            roles[name] = sorted(int(i) for i in order[at:at+n])
            at += n
        tape['client'].append({'cid': cid, **roles})
        np.savez(export/f'inputs/ids{cid}.npz', position=positions, subtype=subtype.astype(np.uint8),
                 original_validation=base+OLD_ROWS+np.arange(ORIGINAL_VALIDATION, dtype=np.int64))
    write(export/'inputs/tape.json', tape)
    np.savez(export/'inputs/scaler.npz', mean=np.zeros(FEATURES), scale=np.ones(FEATURES))
    tx, ty, ty34 = _test_population(np.random.default_rng(seed), num_classes)
    np.save(export/'inputs/test_y.npy', ty)
    np.save(export/'inputs/test_x.npy', tx)
    source = Path(config_source or FIXTURE_CONFIG)
    _write_fixture_config(source, export/'inputs/source/config.yaml')

    files = {}
    for path in sorted(export.rglob('*')):
        if path.is_file() and path.name != 'manifest.json':
            files[str(path.relative_to(export))] = sha(path)
    identity = hashlib.sha256(json.dumps(
        {k: files[k] for k in sorted(files)}, sort_keys=True).encode()).hexdigest()
    write(export/'manifest.json', {'schema': 1, 'identity': identity, 'files': files,
                                   'source': 'observation_fixture'})
    # The recovered 34-class test labels, as prepare_data.py writes them for the real
    # export: an artefact beside the export, checked against its arrays.
    subtypes = builder.subtypes_artefact(export)
    subtypes.mkdir()
    np.save(subtypes/'test_y34.npy', ty34.astype(np.int64))
    write(subtypes/'provenance.json', {
        'export': 'export', 'test_x_sha256': files['inputs/test_x.npy'], 'test_y_sha256': files['inputs/test_y.npy'],
        'pickle': 'fixture', 'pickle_sha256': 'fixture', 'loader': {'module': 'observation_fixture.build_export'},
        'label_mapping': {'coarse': 'includes.mapping.class_mapping_8', 'fine': 'includes.mapping.class_mapping_34'},
        'checks': {k: True for k in builder.REQUIRED_SUBTYPE_CHECKS},
        'files': {'test_y34.npy': sha(subtypes/'test_y34.npy')}})
    return export


def build_corpus(root, export, seed, design, name='data', known_only_shift=None):
    """The observation corpus: client arrays, roles, windows, inventory and manifest, built
    through the production builder's own selection, ownership planner and supply check.

    `known_only_shift`, `(from_interval, delta)`, adds `delta` to every feature of the
    added rows the known-only stream presents from that interval on, so a known-only run
    meets statistics that are genuinely large without any class arriving: the variant the
    observational-calibration checks run on. A window
    also holds exported historical rows outside the tape's roles; those keep their bytes,
    since the export anchor reconciles them, and the additions beside them move."""
    design = od.validate(design)
    n_classes, K = design['num_classes'], design['clients']
    data = Path(root)/name
    data.mkdir(parents=True)
    labels, features = source_table(n_classes)
    np.save(data/'source_labels.npy', labels.astype(np.uint8))
    export_info = builder.load_export(export)
    plan, old, extra, draws, supply = builder.plan_corpus(design, labels, seed, export_info)
    np.save(data/'old_source_order.npy', old)
    np.save(data/'extra_source_order.npy', extra)
    tape_history = od.uses_tape_history(design)
    ys = []
    for cid, entry in enumerate(plan['clients']):
        ids, nold = entry['source_ids'], entry['nold']
        y = od.design_classes(labels[ids], n_classes)
        np.save(data/f'y{cid}.npy', y)
        np.save(data/f'source_ids{cid}.npy', ids)
        x = features[ids].copy()
        if plan['path'] == 'export':
            # the export's bytes, as the builder copies them, rather than the table's
            x[:nold] = np.load(export/f'inputs/x{cid}.npy')
            np.save(data/f'validation_ids{cid}.npy', entry['validation_ids'])
        else:
            m = plan['old_row_map']
            mine = np.flatnonzero(m['new_cid'] == cid)
            for e in range(CLIENTS):
                here = mine[m['export_cid'][mine] == e]
                if len(here):
                    x[m['new_position'][here]] = np.load(export/f'inputs/x{e}.npy')[m['export_position'][here]]
        np.save(data/f'x{cid}.npy', x)
        ys.append(y)
    if plan['old_row_map'] is not None:
        np.savez(data/'old_row_map.npz', **plan['old_row_map'])
        np.save(data/'original_validation_ids.npy', plan['original_validation_ids'])
    np.save(data/'additional_validation_ids.npy', plan['additional_validation_ids'])
    holdings = supply['holdings']
    arrivals = supply['arrivals']
    clients = []
    for cid, (y, entry) in enumerate(zip(ys, plan['clients'])):
        nold = entry['nold']
        if tape_history:
            t = export_info['tape']['client'][cid]
            fit, cal, val = [np.array(t[k], dtype=np.int64) for k in ('fit', 'cal', 'val')]
        else:
            fit, cal, val = od.draw_history(design, y, od.history_seed(seed, cid))
        reserved = np.concatenate((fit, cal, val))
        weights = supply['weights'][cid]
        per_client = {c: arr[:, cid] for c, arr in arrivals.items()}
        windows = od.build_windows(y, reserved, od.window_plan(design, weights, per_client, False),
                                   draws['window_base']+cid, n_classes)
        known = od.build_windows(y, reserved, od.window_plan(design, weights, per_client, True),
                                 draws['known_only_window_base']+cid, n_classes)
        if known_only_shift is not None:
            from_interval, delta = known_only_shift
            shifted_rows = np.unique(known[int(from_interval)-1:].ravel())
            shifted_rows = shifted_rows[shifted_rows >= nold]
            assert not np.isin(shifted_rows, reserved).any()
            x = np.load(data/f'x{cid}.npy')
            x[shifted_rows] += np.float32(delta)
            np.save(data/f'x{cid}.npy', x)
        np.savez(data/f'roles{cid}.npz', fit=fit, cal=cal, val=val,
                 windows=windows, known_only_windows=known)
        clients.append({'cid': cid, 'old_training_rows': int(nold),
                        'added_training_rows': int(len(y)-nold), 'training_rows': int(len(y)),
                        'historical_fit': len(fit), 'historical_cal': len(cal),
                        'historical_val': len(val), 'stream_rows': int(windows.size),
                        'stream_counts': np.bincount(y[windows.ravel()], minlength=n_classes).tolist(),
                        'partition_counts': holdings[:, cid].tolist(),
                        'background_weights': {str(c): n for c, n in weights.items()}})
    # The frozen historical scaler, copied from the export exactly as the builder does,
    # and the common test arrays, symlinked as the builder symlinks them, so verify_files
    # resolves them to the export's bytes.
    with np.load(export/'inputs/scaler.npz') as z:
        np.savez(data/'scaler.npz', mean=z['mean'], scale=z['scale'])
    (data/'test_x.npy').symlink_to((export/'inputs/test_x.npy').resolve())
    test_y_target, test_labels = builder.test_labels_for(design, export_info)
    (data/'test_y.npy').symlink_to(test_y_target)

    # The inventory, shaped by the same file-count rule corpus_inventory checks.
    names = [f'part-{i:05d}-fixture-c000.csv' for i in range(SOURCE_CSV_FILES)]
    train_n = int(SOURCE_CSV_FILES*0.8)
    write(data/'source_files.json', {
        'all_files': names,
        'training': [{'file': n, 'rows': 100, 'bytes': 1000, 'sha256': f'{i:064d}'}
                     for i, n in enumerate(names[:train_n])],
        'test_files': names[int(SOURCE_CSV_FILES*0.95):]})

    files_out = {p.name: sha(p) for p in sorted(data.iterdir())
                 if p.suffix in ('.npy', '.npz', '.json') and p.name != 'building.json'}
    write(data/'manifest.json', {
        **od.flat_fields(design), 'design': design, 'seed': seed,
        'source_rows': int(len(labels)), 'selected_source_rows': int(len(old)+len(extra)),
        'clients': clients, 'features': [f'f{i}' for i in range(FEATURES)],
        'source_export_identity': export_info['manifest']['identity'],
        'holdings': holdings.T.tolist(),
        'arrival_presentation': {str(c): arr.tolist() for c, arr in arrivals.items()},
        'test_labels': test_labels,
        'source_id': 'fixture source ordinal into source_table()',
        'draw_seeds': draws, 'historical_selection_seed': builder.HISTORICAL_SELECTION_SEED,
        'history_seeds': None if tape_history else [od.history_seed(seed, cid) for cid in range(K)],
        'ownership_path': plan['path'],
        'checks': {'nested_selection': True, 'historical_identity': plan['path'] == 'export',
                   'old_row_map': plan['old_row_map'] is not None,
                   'old_feature_bytes_preserved': True, 'unique_windows': True,
                   'known_only_supply': True, 'common_test_unchanged': True},
        'files': files_out})
    return data


def build_fixture(root, seed=42, design=None, config_source=None, export=None,
                  export_seed=None, name='data', known_only_shift=None):
    """Build the corpus, and the export it hangs off unless one is supplied.

    Several seeds share one export, as the real corpora do: the historical anchor, the
    frozen scaler and the common test population do not vary with the seed, and a
    calibration record and the control that consumes it have to agree on all three.

    `observation_identity` and `observation_protocol` read the production export through
    the module-level `SOURCE`, so a fixture has to redirect them. `fixture_source` does
    that as a context manager and restores it afterwards.
    """
    design = od.validate(FIXTURE_DESIGN if design is None else design)
    root = Path(root)
    export_seed = seed if export_seed is None else export_seed
    if export is None:
        export = build_export(root, export_seed, config_source, design['num_classes'])
    else:
        # A supplied export was drawn from one source table, and this corpus reads the
        # table its own class count names. Sharing an eight-class export with a 34-class
        # design would give a corpus whose historical rows come from one draw and whose
        # added rows come from another: the export reconciliation would fail several arrays
        # down, with nothing in the message about the class count, so it is refused here.
        export = Path(export)
        drawn = json.loads((export/'inputs/tape.json').read_text()).get('source_classes', 8)
        if drawn != design['num_classes']:
            raise od.DesignError(
                f'the supplied export was drawn from the {drawn}-class source table and this '
                f"design declares {design['num_classes']} classes; build the export from the "
                f'same class count, or let build_fixture build one')
    data = build_corpus(root, export, seed, design, name=name, known_only_shift=known_only_shift)
    # `design` is the flat form the runners and the tests read; the declaration is beside it.
    return Fixture(root=root, export=export, data=data, seed=seed, design=od.flat_fields(design),
                   declaration=design)


def config_export(root):
    """A minimal export holding only `inputs/source/config.yaml`, the tracked fixture
    configuration: enough for `observation_protocol.configuration` on a manifest built by
    hand. It has no arrays, so nothing that computes an anchor or an identity can use it."""
    export = Path(root)/'config-export'
    (export/'inputs'/'source').mkdir(parents=True, exist_ok=True)
    (export/'inputs'/'source'/'config.yaml').write_bytes(FIXTURE_CONFIG.read_bytes())
    return export


class fixture_source:
    """Point every module that reads the historical export at the fixture's one."""

    MODULES = ('build_observation_data', 'observation_identity', 'observation_protocol')

    def __init__(self, export):
        self.export = Path(export)
        self.saved = {}

    def __enter__(self):
        import importlib
        # Every module is imported before any is redirected. A module first imported after
        # `build_observation_data` is redirected copies the redirected path as its own
        # `SOURCE`, which would then be saved as its original and restored on exit.
        modules = {name: importlib.import_module(name) for name in self.MODULES}
        for name, module in modules.items():
            self.saved[name] = module.SOURCE
        for module in modules.values():
            module.SOURCE = self.export
        return self

    def __exit__(self, *exc):
        import importlib
        for name, value in self.saved.items():
            importlib.import_module(name).SOURCE = value
        return False
