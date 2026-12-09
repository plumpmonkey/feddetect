"""Entry verification must fail where it claims to.

Each test exercises one identity collision or bypass that entry verification refuses. The
dataset and the historical export are large, so the fixtures build a minimal stand-in of
both rather than copying either. No test reads or writes the real corpus.
"""
import json
import shutil

import numpy as np
import pytest

import build_observation_data as builder
import observation_identity as oi
from observation_identity import IdentityError

# The stand-in source: one class over 600 rows, so the historical selection is 60 rows and
# every seed's additions are 60 more, which the planner folds into ten clients of six and
# splits into five owned additions and one validation row each. Small enough to build in
# milliseconds, and the same selection and planner the real corpus uses.
STAND_IN_SOURCE_ROWS = 600


def _export(root):
    """A stand-in historical export: the consumed files, with a matching manifest."""
    source = root/'export'
    (source/'inputs/source').mkdir(parents=True)
    tape = {'client': [{'cid': c, 'fit': [0], 'cal': [1], 'val': [2]} for c in range(10)]}
    (source/'inputs/tape.json').write_text(json.dumps(tape))
    np.savez(source/'inputs/scaler.npz', mean=np.zeros(46), scale=np.ones(46))
    (source/'inputs/source/config.yaml').write_text('num_classes: 8\n')
    for name in ('test_x', 'test_y'):
        np.save(source/f'inputs/{name}.npy', np.zeros((4, 46), np.float32) if name == 'test_x'
                else np.zeros(4, np.int64))
    for cid in range(10):
        np.savez(source/f'inputs/ids{cid}.npz', position=np.arange(3*cid, 3*cid+3), subtype=np.zeros(3, np.uint8),
                 original_validation=np.arange(0))
        np.save(source/f'inputs/x{cid}.npy', np.full((3, 46), cid, np.float32))
        np.save(source/f'inputs/y{cid}.npy', np.zeros(3, np.int64))
    files = {name: oi.sha(source/name) for name in oi.CONSUMED_EXPORT_FILES}
    (source/'manifest.json').write_text(json.dumps({'identity': 'stored-scalar', 'files': files}))
    return source


def _dataset(root, source, seed=42):
    """A stand-in built dataset whose history matches the export."""
    data = root/f'data{seed}'
    data.mkdir()
    import observation_design as od
    design = od.validate({
        'schema': 2, 'name': 'stand-in', 'subset_percent': 20, 'num_classes': 8, 'clients': 10,
        'ownership': {'family': 'STRATIFIED'}, 'initial_classes': [0, 1, 7], 'history': {'source': 'tape'},
        'window_size': 1, 'observation_intervals': 2, 'arrivals': [], 'initial_training_rounds': 3,
        'label_release_lag': 1, 'final_round': 51, 'budget_per_client': 100,
        'post_discovery_budget_per_client': 36000, 'post_discovery_drain_rounds': 10})
    # The ownership files step 3 recomputes, written from the planner's own allocation.
    labels = np.zeros(STAND_IN_SOURCE_ROWS, np.uint8)
    old, extra, draws = builder.select_source(labels, seed, design['subset_percent'])
    identities = []
    for cid in range(10):
        with np.load(source/f'inputs/ids{cid}.npz') as z:
            identities.append({k: z[k] for k in ('position', 'subtype', 'original_validation')})
    plan = builder.plan_ownership(design, labels, old, extra, identities, draws)
    np.save(data/'source_labels.npy', labels)
    np.save(data/'old_source_order.npy', old)
    np.save(data/'extra_source_order.npy', extra)
    np.save(data/'additional_validation_ids.npy', plan['additional_validation_ids'])
    clients = []
    for cid in range(10):
        entry = plan['clients'][cid]
        assert entry['nold'] == 3 and len(entry['source_ids']) == 8, 'the stand-in source does not fold into 3 + 5 rows'
        np.save(data/f'source_ids{cid}.npy', entry['source_ids'])
        np.save(data/f'validation_ids{cid}.npy', entry['validation_ids'])
        history = np.load(source/f'inputs/x{cid}.npy')
        np.save(data/f'x{cid}.npy', np.vstack([history, np.full((5, 46), -1, np.float32)]))
        np.save(data/f'y{cid}.npy', np.zeros(8, np.int64))
        entry = json.loads((source/'inputs/tape.json').read_text())['client'][cid]
        np.savez(data/f'roles{cid}.npz',
                 fit=np.asarray(entry['fit'], np.int64), cal=np.asarray(entry['cal'], np.int64),
                 val=np.asarray(entry['val'], np.int64),
                 windows=np.arange(3, 5, dtype=np.int64).reshape(2, 1),
                 known_only_windows=np.arange(5, 7, dtype=np.int64).reshape(2, 1))
        clients.append({'cid': cid, 'old_training_rows': 3, 'training_rows': 8})
    for name in ('test_x.npy', 'test_y.npy', 'scaler.npz'):
        shutil.copyfile(source/f'inputs/{name}', data/name)
    (data/'source_files.json').write_text(json.dumps({
        'all_files': [f'part{i:03d}.csv' for i in range(20)],
        'training': [{'file': f'part{i:03d}.csv'} for i in range(16)],
        'test_files': [f'part{i:03d}.csv' for i in range(19, 20)]}))
    manifest = {**od.flat_fields(design), 'design': design, 'seed': seed, 'source_rows': STAND_IN_SOURCE_ROWS,
                'selected_source_rows': int(len(old)+len(extra)), 'clients': clients,
                'features': [f'f{i}' for i in range(46)], 'source_export_identity': 'stored-scalar',
                'holdings': [[8, 0, 0, 0, 0, 0, 0, 0] for _ in range(10)], 'arrival_presentation': {},
                'ownership_path': 'export', 'test_labels': None}
    manifest['files'] = {p.name: oi.sha(p) for p in sorted(data.iterdir())}
    (data/'manifest.json').write_text(json.dumps(manifest))
    return data, manifest


@pytest.fixture
def world(tmp_path):
    source = _export(tmp_path)
    data, manifest = _dataset(tmp_path, source)
    return tmp_path, source, data, manifest


def _rehash(data, manifest):
    manifest['files'] = {p.name: oi.sha(p) for p in sorted(data.iterdir()) if p.name != 'manifest.json'}
    (data/'manifest.json').write_text(json.dumps(manifest))


def test_identity_is_shared_across_seeds_but_not_across_designs(world):
    root, source, data, manifest = world
    other, other_manifest = _dataset(root, source, seed=43)
    first, _ = oi.procedure_identity(data, manifest, source)
    second, _ = oi.procedure_identity(other, other_manifest, source)
    assert first == second, 'two seeds of one design must share the procedure identity'
    other_manifest['window_size'] = 2
    changed, _ = oi.procedure_identity(other, other_manifest, source)
    assert changed != first, 'a different design must not share the identity'


def test_altered_export_tape_changes_the_anchor_despite_a_stale_identity_scalar(world):
    """The anchor is recomputed from the export's files, so a stale stored identity scalar
    does not hide a changed tape."""
    root, source, data, manifest = world
    before, _ = oi.procedure_identity(data, manifest, source)
    tape = json.loads((source/'inputs/tape.json').read_text())
    tape['client'][0]['fit'], tape['client'][0]['cal'] = tape['client'][0]['cal'], tape['client'][0]['fit']
    (source/'inputs/tape.json').write_text(json.dumps(tape))
    export_manifest = json.loads((source/'manifest.json').read_text())
    export_manifest['files']['inputs/tape.json'] = oi.sha(source/'inputs/tape.json')
    (source/'manifest.json').write_text(json.dumps(export_manifest))   # identity scalar untouched
    after, _ = oi.procedure_identity(data, manifest, source)
    assert after != before


def test_export_file_disagreeing_with_its_recorded_hash_is_refused(world):
    root, source, data, manifest = world
    (source/'inputs/source/config.yaml').write_text('num_classes: 2\n')
    with pytest.raises(IdentityError, match='differs from its recorded hash'):
        oi.export_anchor(source)


def test_deleting_a_manifest_entry_does_not_exempt_a_required_input(world):
    root, source, data, manifest = world
    manifest['files'].pop('test_x.npy')
    (data/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(IdentityError, match='does not record required inputs'):
        oi.verify_files(data, manifest, required=('test_x.npy',))


def test_unrecorded_file_in_the_dataset_is_refused(world):
    root, source, data, manifest = world
    (data/'extra.npy').write_bytes(b'0')
    with pytest.raises(IdentityError, match='does not record'):
        oi.verify_files(data, manifest)


def test_input_changed_after_entry_is_caught_at_the_end_of_the_run(world):
    root, source, data, manifest = world
    inventory = oi.verify_files(data, manifest)
    np.save(data/'x0.npy', np.zeros((8, 46), np.float32))
    with pytest.raises(IdentityError, match='changed during the run'):
        oi.verify_unchanged(data, inventory)


def test_symlinked_test_array_is_hashed_by_content_not_by_link(world):
    root, source, data, manifest = world
    (data/'test_x.npy').unlink()
    (data/'test_x.npy').symlink_to((source/'inputs/test_x.npy').resolve())
    inventory = oi.verify_files(data, manifest)         # same content through the link
    np.save(source/'inputs/test_x.npy', np.ones((4, 46), np.float32))
    with pytest.raises(IdentityError, match='changed during the run'):
        oi.verify_unchanged(data, inventory)


def test_history_reconciliation_catches_altered_feature_bytes(world):
    root, source, data, manifest = world
    x = np.load(data/'x0.npy')
    x[1, 0] = 99.0
    np.save(data/'x0.npy', x)
    _rehash(data, manifest)
    with pytest.raises(IdentityError, match='historical features'):
        oi.reconcile_history(data, manifest, source)


def test_history_reconciliation_catches_a_swapped_role(world):
    root, source, data, manifest = world
    with np.load(data/'roles0.npz') as z:
        roles = {k: z[k] for k in z}
    roles['fit'], roles['cal'] = roles['cal'], roles['fit']
    np.savez(data/'roles0.npz', **roles)
    _rehash(data, manifest)
    with pytest.raises(IdentityError, match='historical fit rows differ'):
        oi.reconcile_history(data, manifest, source)


def test_corpus_inventory_enforces_the_file_count_split(world):
    root, source, data, manifest = world
    inventory = json.loads((data/'source_files.json').read_text())
    inventory['training'].append({'file': 'part016.csv'})
    (data/'source_files.json').write_text(json.dumps(inventory))
    with pytest.raises(IdentityError, match='file-count split rule'):
        oi.corpus_inventory(data)


def test_window_shape_disagreeing_with_the_declared_design_is_refused(world):
    root, source, data, manifest = world
    # A flat field that disagrees with the design block is refused before anything else.
    manifest['window_size'] = 7
    with pytest.raises(IdentityError, match='disagrees with its design block'):
        oi.verify_design(data, manifest)
    # A consistent declaration the arrays do not match is refused on the arrays.
    manifest['design']['window_size'] = 7
    with pytest.raises(IdentityError, match='design declares'):
        oi.verify_design(data, manifest)


@pytest.mark.parametrize('role,seed,ok', [
    ('control', 45, True), ('control', 42, False), ('control', 48, False),
    ('arrival', 42, True), ('arrival', 45, False)])
def test_reserved_seed_rule_permits_the_controls_it_is_meant_to_permit(role, seed, ok):
    """A control runs on a reserved seed and only there; an arrival run on any seed but a
    reserved one."""
    record = {'seeds': '42,43,44', 'reserved': '45,46,47'}
    if ok:
        oi.check_seed_role(role, seed, record)
    else:
        with pytest.raises(IdentityError):
            oi.check_seed_role(role, seed, record)


@pytest.mark.parametrize('seed,ok', [(42, True), (45, False)])
def test_a_producer_is_judged_against_the_reserved_seeds_it_declares(seed, ok):
    """It has no record to read them from, so the declaration is the only source."""
    if ok:
        oi.check_seed_role('calibration', seed, None, reserved_declared='45,46,47')
    else:
        with pytest.raises(IdentityError, match='cannot calibrate'):
            oi.check_seed_role('calibration', seed, None, reserved_declared='45,46,47')


def test_a_record_without_reserved_seeds_is_refused_for_a_control():
    with pytest.raises(IdentityError, match='no reserved control seeds'):
        oi.check_seed_role('control', 45, {'seeds': '42'})


def test_producer_must_not_consume_a_record_and_consumer_must_have_one(world):
    root, source, data, manifest = world
    with pytest.raises(IdentityError, match='requires a bound calibration record'):
        oi.verify_entry(data, manifest, 'arrival', 42, record=None, source=source)
    with pytest.raises(IdentityError, match='must not consume'):
        oi.verify_entry(data, manifest, 'calibration', 42, source=source,
                        reserved_declared='45,46,47', record={'seeds': '42', 'reserved': '45'})


def test_producer_completes_entry_and_still_gets_a_procedure_identity(world):
    root, source, data, manifest = world
    result = oi.verify_entry(data, manifest, 'calibration', 42, source=source,
                             required=('test_x.npy', 'test_y.npy'), reserved_declared='45,46,47')
    assert result['procedure_identity'] == oi.procedure_identity(data, manifest, source)[0]
    assert result['provenance']['seed'] == 42
    # The manifest is itself an input, so the exit inventory covers it too.
    assert set(result['inventory']) == set(manifest['files']) | {'manifest.json'}


def test_declared_seed_must_equal_the_manifest_seed(world):
    root, source, data, manifest = world
    with pytest.raises(IdentityError, match='is not the declared seed'):
        oi.verify_entry(data, manifest, 'calibration', 43, source=source, reserved_declared='45,46,47')


def test_seed_42_reproduces_the_reference_corpus_constants():
    """The historical selection seed is fixed at 42, and seed 42 gives these draw seeds."""
    from build_observation_data import HISTORICAL_SELECTION_SEED, draw_seeds
    assert HISTORICAL_SELECTION_SEED == 42
    assert draw_seeds(42) == {'additions': 2042, 'ownership': 42, 'validation': 42,
                              'window_base': 42000, 'known_only_window_base': 142000}


@pytest.mark.parametrize('seed', [43, 44, 45, 46, 47])
def test_every_varying_draw_moves_with_the_seed(seed):
    from build_observation_data import draw_seeds
    base, other = draw_seeds(42), draw_seeds(seed)
    assert all(base[k] != other[k] for k in base), f'a draw did not move at seed {seed}'


def test_window_seed_blocks_do_not_collide_across_seeds_or_streams():
    """Ten clients per seed, and the arrival and known-only streams must stay disjoint."""
    from build_observation_data import draw_seeds
    used = set()
    for seed in range(42, 52):
        draws = draw_seeds(seed)
        block = {draws['window_base']+cid for cid in range(10)}
        block |= {draws['known_only_window_base']+cid for cid in range(10)}
        assert len(block) == 20, f'seed {seed} reuses a window seed'
        assert not block & used, f'seed {seed} collides with an earlier seed'
        used |= block


def test_changing_a_varying_draw_changes_the_observed_rows_not_just_their_order():
    """build_windows permutes then takes prefixes, so a seed change moves the row set."""
    import observation_design as od
    from build_observation_data import build_windows
    y = np.repeat(np.arange(8), [200000, 400000, 20000, 0, 2000, 0, 0, 100000])
    reserved = np.arange(10000)
    design = od.validate(od.REPRODUCTION)
    holdings = np.tile(np.bincount(y, minlength=8)[:, None], (1, 10))
    arrivals = {c: a[:, 0] for c, a in od.arrival_counts(design, holdings).items()}
    plan = od.window_plan(design, {0: 2, 1: 4, 7: 1}, arrivals, known_only=False)
    first = build_windows(y, reserved, plan, 42000, 8)
    second = build_windows(y, reserved, plan, 43000, 8)
    assert set(first.ravel()) != set(second.ravel())


def test_a_file_added_during_the_run_is_caught_at_exit(world):
    """Rehashing the entry inventory alone cannot see a file that was not there."""
    root, source, data, manifest = world
    inventory = oi.verify_files(data, manifest)
    (data/'slipped-in.npy').write_bytes(b'0')
    with pytest.raises(IdentityError, match='files appeared in the dataset during the run'):
        oi.verify_unchanged(data, inventory)


def test_a_rewritten_manifest_is_caught_at_exit(world):
    """The file hashes would agree with the new manifest; the manifest hash would not."""
    root, source, data, manifest = world
    inventory = oi.verify_files(data, manifest)
    manifest['final_round'] = 99
    (data/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(IdentityError, match='manifest.json'):
        oi.verify_unchanged(data, inventory)


def test_the_mapping_contract_survives_a_serialisation_round_trip():
    """Flower clients are stateless between rounds; the mapping travels as a dict."""
    import contextlib
    import io
    from knowledge import ClientKnowledgeState
    with contextlib.redirect_stdout(io.StringIO()):
        s = ClientKnowledgeState([0, 1, 7], dataset_num_classes=8, has_other_class=False)
        s.add_confirmed_threat(2)
        s.add_confirmed_threat(4)
        restored = ClientKnowledgeState.from_dict(s.to_dict())
    assert restored.class_mapping == {0: 0, 1: 1, 7: 2, 2: 3, 4: 4} == s.class_mapping
    assert restored.trained_specific_classes == [0, 1, 7, 2, 4]
    assert restored.model_architecture_classes == 5
    assert restored.has_other_class is False
    with pytest.raises(KeyError):
        restored.get_model_class(3)


# --------------------------------------------------------- evaluation, reconciliation and input protection

def test_benign_false_attacks_counts_every_attack_column(tmp_path):
    """Every attack column counts: a model that calls every Benign row DDoS scores every row
    as a Benign false attack and none as Other."""
    from training import configure_tf
    configure_tf()
    import contextlib
    import io as _io
    from model import load_model
    from run_observation_annotated import evaluate
    from run_observation_chronological import MemoryWatch

    mapping = {0: 0, 1: 1, 7: 2}
    with contextlib.redirect_stdout(_io.StringIO()):
        model = load_model(46, 3, .001, has_other_class=False)
    w = model.get_weights()
    w[-1] = np.array([0., 50., 0.], dtype=w[-1].dtype)     # predict DDoS for everything
    model.set_weights(w)
    y = np.zeros(64, dtype=np.int64)                        # every row is truly Benign
    x = np.zeros((64, 46), dtype=np.float32)
    watch = MemoryWatch()
    try:
        out = evaluate(model, x, y, mapping, watch, has_other_class=False)
    finally:
        watch.stop.set()
    assert out['benign_false_attacks_per_100000'] == 100000.0, 'every Benign row was called DDoS'
    assert out['benign_to_other_per_100000'] == 0.0, 'there is no Other neuron to be predicted'


def test_reconciliation_catches_altered_historical_labels(world):
    root, source, data, manifest = world
    y = np.load(data/'y0.npy')
    y[1] = 7
    np.save(data/'y0.npy', y)
    _rehash(data, manifest)
    with pytest.raises(IdentityError, match='historical labels'):
        oi.reconcile_history(data, manifest, source)


def test_reconciliation_catches_a_swapped_common_test_population(world):
    """Every reported number is measured on it, and each dataset stays self-consistent."""
    root, source, data, manifest = world
    np.save(data/'test_y.npy', np.ones(4, np.int64))
    _rehash(data, manifest)
    with pytest.raises(IdentityError, match='common test population'):
        oi.reconcile_history(data, manifest, source)


def test_an_inventory_without_all_files_is_refused_rather_than_given_a_weaker_identity(world):
    root, source, data, manifest = world
    inventory = json.loads((data/'source_files.json').read_text())
    del inventory['all_files']
    (data/'source_files.json').write_text(json.dumps(inventory))
    with pytest.raises(IdentityError, match='records no all_files'):
        oi.corpus_inventory(data)


def test_a_calibration_producer_must_declare_its_reserved_seeds(world):
    """It consumes no record, so a record-derived reserved set is empty and never fires."""
    root, source, data, manifest = world
    with pytest.raises(IdentityError, match='declares its reserved control seeds'):
        oi.verify_entry(data, manifest, 'calibration', 42, source=source)
    with pytest.raises(IdentityError, match='cannot calibrate'):
        oi.verify_entry(data, manifest, 'calibration', 42, source=source, reserved_declared='42,45')
    oi.verify_entry(data, manifest, 'calibration', 42, source=source, reserved_declared='45,46,47')


def test_negative_row_identities_are_refused(world):
    """-1 and the last positive index name one row while comparing as two."""
    root, source, data, manifest = world
    with np.load(data/'roles0.npz') as z:
        roles = {k: z[k] for k in z}
    roles['windows'] = np.array([[3], [-1]], dtype=np.int64)
    np.savez(data/'roles0.npz', **roles)
    _rehash(data, manifest)
    with pytest.raises(IdentityError, match='index outside'):
        oi.verify_design(data, manifest)


def test_out_of_range_and_non_integer_row_identities_are_refused(world):
    root, source, data, manifest = world
    with np.load(data/'roles0.npz') as z:
        roles = {k: z[k] for k in z}
    roles['windows'] = np.array([[3], [9999]], dtype=np.int64)
    np.savez(data/'roles0.npz', **roles)
    _rehash(data, manifest)
    with pytest.raises(IdentityError, match='index outside'):
        oi.verify_design(data, manifest)
    roles['windows'] = np.array([[3.0], [4.0]])
    np.savez(data/'roles0.npz', **roles)
    _rehash(data, manifest)
    with pytest.raises(IdentityError, match='not integer row identities'):
        oi.verify_design(data, manifest)


def test_frozen_inputs_refuse_a_write_and_are_restored(world):
    """Entry and exit hashes cannot see an edit that is undone in between."""
    root, source, data, manifest = world
    inventory = oi.verify_files(data, manifest)
    modes = oi.freeze_inputs(data, inventory)
    try:
        with pytest.raises(PermissionError):
            with (data/'y0.npy').open('ab') as f:
                f.write(b'x')
    finally:
        oi.thaw_inputs(modes)
    with (data/'y0.npy').open('ab') as f:      # writable again once thawed
        pass


def test_an_empty_reserved_declaration_is_refused(world):
    """An empty set satisfies the rule while holding nothing back."""
    root, source, data, manifest = world
    with pytest.raises(IdentityError, match='non-empty reserved control set'):
        oi.verify_entry(data, manifest, 'calibration', 42, source=source, reserved_declared='')


def test_freezing_protects_the_directory_not_only_the_files(world):
    """An unwritable file in a writable directory can be unlinked and replaced."""
    root, source, data, manifest = world
    inventory = oi.verify_files(data, manifest)
    modes = oi.freeze_inputs(data, inventory)
    try:
        with pytest.raises(PermissionError):
            (data/'y0.npy').unlink()
        with pytest.raises(PermissionError):
            (data/'newly-added.npy').write_bytes(b'0')
    finally:
        oi.thaw_inputs(modes)
    (data/'y0.npy').unlink()          # writable again once thawed


def test_a_failure_to_protect_an_input_raises_rather_than_passing_silently(world, monkeypatch):
    root, source, data, manifest = world
    inventory = oi.verify_files(data, manifest)
    real = oi.Path.chmod

    def refuse(self, mode):
        raise OSError('read-only filesystem')

    monkeypatch.setattr(oi.Path, 'chmod', refuse)
    with pytest.raises(IdentityError, match='cannot hold the inputs read-only'):
        oi.freeze_inputs(data, inventory)
    monkeypatch.setattr(oi.Path, 'chmod', real)


@pytest.mark.parametrize('module', ['run_observation_chronological', 'run_observation_supervised'])
def test_a_reference_runner_restores_permissions_when_initialisation_fails(world, monkeypatch, module, tmp_path):
    """A failure during initialisation leaves the inputs' permissions as they were."""
    import importlib

    import training as engine
    root, source, data, manifest = world
    runner = importlib.import_module(module)
    monkeypatch.setattr(oi, 'SOURCE', source)
    monkeypatch.setattr(runner.observation_identity, 'SOURCE', source)

    def fail():
        raise RuntimeError('initialisation failed before the main loop')

    monkeypatch.setattr(engine, 'configure_tf', fail)
    before = {p.name: p.stat().st_mode for p in sorted(data.iterdir())}
    with pytest.raises(RuntimeError, match='initialisation failed'):
        runner.run(data, tmp_path/f'out-{module}', seed=42)
    after = {p.name: p.stat().st_mode for p in sorted(data.iterdir())}
    assert after == before, 'the inputs were left read-only by a failed initialisation'
    assert data.stat().st_mode & 0o200, 'the dataset directory was left unwritable'
