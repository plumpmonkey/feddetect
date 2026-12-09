"""The entry sequence and the identity separation, on a corpus small enough to build here.

`preflight_observation.py` runs the runners themselves against this fixture, which takes
minutes. These are the checks that need a real corpus but not a real run: the eight-step
entry sequence, the procedure-identity separation two seeds depend on, and the refusals
that keep a record bound to the procedure it was produced under.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import flwr  # Initialise Ray logging during collection, before per-test stream capture.

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration_compat as cc  # noqa: E402
import observation_fixture as of  # noqa: E402
import observation_identity as oi  # noqa: E402


@pytest.fixture(scope='module')
def corpora():
    """One export, two seeds: a calibration seed and a reserved control seed."""
    work = Path(tempfile.mkdtemp(prefix='observation-fixture-'))
    try:
        calibration = of.build_fixture(work, seed=42, name='data42')
        control = of.build_fixture(work, seed=45, export=calibration.export, name='data45')
        with of.fixture_source(calibration.export):
            yield calibration, control
    finally:
        shutil.rmtree(work, ignore_errors=True)


REQUIRED = ('test_x.npy', 'test_y.npy', 'scaler.npz', 'source_files.json')


@pytest.mark.parametrize('module', ['run_observation_chronological',
                                   'run_observation_supervised', 'run_observation_annotated'])
def test_setup_failure_records_error_and_releases_inputs_and_watch(corpora, tmp_path, monkeypatch, module):
    import importlib
    import model
    runner = importlib.import_module(module)
    calibration, _ = corpora
    watches = []
    real_watch = runner.MemoryWatch
    def watch_factory():
        watch = real_watch()
        watches.append(watch)
        return watch
    def fail(*args, **kwargs):
        raise RuntimeError('induced model setup failure')
    monkeypatch.setattr(runner, 'MemoryWatch', watch_factory)
    monkeypatch.setattr(model, 'load_model', fail)
    output = tmp_path/'failed-run'
    kwargs = {'role': 'calibration', 'reserved_seeds': '45,46,47', 'acquisition': 'session'} if module.endswith('annotated') else {}
    with pytest.raises(RuntimeError, match='induced model setup failure'):
        runner.run(calibration.data, output, seed=42, **kwargs)
    assert 'induced model setup failure' in (output/'stdout.log').read_text()
    assert 'induced model setup failure' in json.loads((output/'failed.json').read_text())['error']
    assert not (output/'complete.json').exists()
    modes = json.loads((output/'input_modes.json').read_text())
    assert all(Path(path).stat().st_mode == mode for path, mode in modes.items())
    assert watches and all(not watch.thread.is_alive() for watch in watches)


# ------------------------------------------------------------------ the entry sequence
def test_a_reference_run_passes_the_entry_sequence(corpora):
    calibration, _ = corpora
    entry = oi.verify_entry(calibration.data, calibration.manifest, 'reference', 42,
                            required=REQUIRED)
    assert len(entry['procedure_identity']) == 64
    assert entry['provenance']['seed'] == 42
    assert entry['inventory']['manifest.json']


def test_a_calibration_producer_runs_the_session_policy_only(corpora, tmp_path):
    """A calibration producer runs the session policy only: drain and periodic are refused
    before any output directory is created."""
    import run_observation_annotated as annotated
    calibration, _ = corpora
    for policy in ('drain', 'periodic'):
        with pytest.raises(ValueError, match='session policy only'):
            annotated.run(calibration.data, tmp_path/policy, seed=42, role='calibration',
                          reserved_seeds='45,46,47', acquisition=policy)
        assert not (tmp_path/policy).exists()


def test_a_calibration_producer_must_declare_reserved_seeds(corpora):
    calibration, _ = corpora
    with pytest.raises(oi.IdentityError, match='reserved control seeds'):
        oi.verify_entry(calibration.data, calibration.manifest, 'calibration', 42,
                        required=REQUIRED)
    oi.verify_entry(calibration.data, calibration.manifest, 'calibration', 42,
                    required=REQUIRED, reserved_declared='45,46,47')


def test_a_calibration_producer_cannot_use_a_reserved_seed(corpora):
    _, control = corpora
    with pytest.raises(oi.IdentityError, match='reserved for control evaluation'):
        oi.verify_entry(control.data, control.manifest, 'calibration', 45,
                        required=REQUIRED, reserved_declared='45,46,47')


def test_the_declared_seed_must_be_the_manifest_seed(corpora):
    calibration, _ = corpora
    with pytest.raises(oi.IdentityError, match='not the declared seed'):
        oi.verify_entry(calibration.data, calibration.manifest, 'reference', 45,
                        required=REQUIRED)


def test_a_consumer_without_a_record_is_refused(corpora):
    calibration, _ = corpora
    with pytest.raises(oi.IdentityError, match='requires a bound calibration record'):
        oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42, required=REQUIRED)


def _record_for(corpora, policy, identity, seed=42):
    """A validated-looking record whose scope is one acquisition policy's.

    It carries the components a real record stores, so it passes
    `calibration_compat.require_observation_record` and the check under test is the one the
    case is about.
    """
    import observation_identity as oi
    import observation_protocol as op
    import set_alarm_k
    calibration, _ = corpora
    components = oi.procedure_identity(calibration.data, calibration.manifest)[1]
    cfg = op.configuration(calibration.data, Path('/tmp/unused'), known_only=True,
                           procedure_identity=identity, acquisition=policy)
    # procedure version 2's conformal record of one producer
    return {'status': 'validated', 'recipe': 'conformal', 'alarm_tau': '-2.0', 'alpha': '0.5', 'rank': '1', 'k': '1', 'achieved': '0.5', 'stream_scores': '-2.0', 'base': identity,
            'seeds': str(seed), 'runs': 'calibration',
            'reserved': '45,46,47', 'partition': 'STRATIFIED', 'clients': '10',
            'rounds': '9', 'config': 'none',
            'condition': 'fixture-stratified10', 'num_classes': '8', 'feedback': 'observational',
            'date': '2000-01-02T00:00:00', 'components': components,
            'scope': set_alarm_k.scope_token(set_alarm_k.calibration_scope(cfg))}


def _config_for(corpora, policy, identity):
    import observation_protocol as op
    calibration, _ = corpora
    return op.configuration(calibration.data, Path('/tmp/unused'), known_only=False,
                            procedure_identity=identity, acquisition=policy)


def test_the_periodic_control_may_read_the_method_arms_record(corpora):
    """One record serves both acquisition arms: the periodic control reads a record
    derived under the method arm, with a permission on the two trigger keys only.

    The control's alarms direct no draw, so its thresholds are diagnostic.
    """
    import observation_protocol as op
    calibration, _ = corpora
    identity = oi.procedure_identity(calibration.data, calibration.manifest)[0]
    record = _record_for(corpora, 'session', identity)
    permitted = cc.validate_calibration(record, _config_for(corpora, 'periodic', identity),
                                        record['components'])
    assert [p['key'] for p in permitted] == ['annotation.sessions.trigger',
                                             'annotation.trigger']
    assert all(p['record'] == 'alarm' and p['run'] == 'schedule' for p in permitted)
    # and a run of the arm it was derived under carries no permission at all
    assert cc.validate_calibration(record, _config_for(corpora, 'session', identity),
                                   record['components']) == []


def test_the_method_arm_may_not_read_the_controls_record(corpora):
    """One-directional. The method's threshold decides when its sessions open, so it has to
    come from a run under the method's own procedure."""
    import observation_protocol as op
    calibration, _ = corpora
    identity = oi.procedure_identity(calibration.data, calibration.manifest)[0]
    record = _record_for(corpora, 'periodic', identity)
    with pytest.raises(ValueError, match='annotation.sessions.trigger'):
        cc.validate_calibration(record, _config_for(corpora, 'session', identity),
                                record['components'])


def test_the_permission_admits_nothing_but_those_two_fields(corpora):
    """A named pair, not an entry in SCOPE_EXCLUDED: the drain differs from the session
    policy in the budget and the session block too, and stays refused."""
    import observation_protocol as op
    calibration, _ = corpora
    identity = oi.procedure_identity(calibration.data, calibration.manifest)[0]
    record = _record_for(corpora, 'session', identity)
    with pytest.raises(ValueError, match='post_discovery_budget_per_client|total_budget|sessions'):
        cc.validate_calibration(record, _config_for(corpora, 'drain', identity),
                                record['components'])
    # and the permission is on the exact pair of values, not on the key
    doctored = dict(record, scope=record['scope'].replace('"trigger":"alarm"', '"trigger":"always"'))
    with pytest.raises(ValueError, match='trigger'):
        cc.validate_calibration(doctored, _config_for(corpora, 'periodic', identity),
                                record['components'])


def _record_with(corpora, change):
    """A session record whose stored components are this corpus's with `change` applied,
    its base and its scope's procedure identity recomputed from them, as a record set under
    those components would carry."""
    import copy
    import json
    import observation_identity as oi
    import set_alarm_k
    calibration, _ = corpora
    identity, components = oi.procedure_identity(calibration.data, calibration.manifest)
    stored = copy.deepcopy(components)
    change(stored)
    base = oi.components_digest(stored)
    record = _record_for(corpora, 'session', identity)
    scope = json.loads(record['scope'])
    scope['observation_procedure_identity'] = base
    return dict(record, base=base, components=stored, scope=set_alarm_k.scope_token(scope)), identity


def _other_source(components):
    components['code']['client.py'] = '0' * 64


def test_a_record_from_other_source_code_is_read_and_both_identities_are_recorded(corpora):
    """A source-code difference alone is not a refusal. The entry returns the record's
    procedure identity beside the run's and names the differing source file."""
    calibration, _ = corpora
    record, identity = _record_with(corpora, _other_source)
    assert record['base'] != identity
    entry = oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42,
                            cfg=_config_for(corpora, 'session', identity), record=record,
                            required=REQUIRED)
    source = entry['calibration_source']
    assert source == {'record_procedure_identity': record['base'],
                      'run_procedure_identity': identity, 'same_source': False,
                      'differing_source_files': ['client.py']}
    assert entry['procedure_identity'] == identity


def test_a_record_pinned_by_its_digest_is_read_and_any_edit_to_it_is_refused(corpora):
    """A consumer pinned to a calibration's digest reads that calibration and records the
    digest. The same record with a finite threshold changed, its components and identity
    sidecar intact, is refused before it is used."""
    calibration, _ = corpora
    record, identity = _record_with(corpora, lambda c: None)
    pin = cc.record_digest(record)
    cfg = _config_for(corpora, 'session', identity)
    entry = oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42, cfg=cfg,
                            record=record, required=REQUIRED, record_digest=pin)
    assert entry['calibration_record_digest'] == pin
    # a threshold and its stream score changed together, so the record's own checks pass
    edited = dict(record, alarm_tau='-999.0', stream_scores='-999.0')
    assert cc.validate_calibration(edited, cfg, record['components']) == [], \
        'the edit is one the record\'s own checks accept'
    with pytest.raises(oi.IdentityError, match='not the record this run was launched to read'):
        oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42, cfg=cfg,
                        record=edited, required=REQUIRED, record_digest=pin)


def test_a_run_that_reads_no_record_is_not_pinned_to_one(corpora):
    calibration, _ = corpora
    with pytest.raises(oi.IdentityError, match='pinned to none'):
        oi.verify_entry(calibration.data, calibration.manifest, 'calibration', 42,
                        required=REQUIRED, reserved_declared='45,46,47', record_digest='ab' * 32)


def test_a_record_from_the_same_source_says_so(corpora):
    calibration, _ = corpora
    record, identity = _record_with(corpora, lambda c: None)
    entry = oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42,
                            cfg=_config_for(corpora, 'session', identity), record=record,
                            required=REQUIRED)
    assert entry['calibration_source']['same_source'] is True
    assert entry['calibration_source']['record_procedure_identity'] == identity


@pytest.mark.parametrize('change,message', [
    (lambda c: c['design'].update(window_size=c['design']['window_size'] + 1),
     'design.window_size differs'),
    (lambda c: c.update(procedure_version=c['procedure_version'] + 1), 'procedure_version differs'),
    (lambda c: c.pop('procedure_version'), 'states no procedure_version'),
    (lambda c: c.update(anchor='0' * 64), 'anchor differs'),
    (lambda c: c.update(corpus={'x0.npy': 'another corpus'}), 'corpus differs'),
    (lambda c: c.update(runtime={**c['runtime'], 'tensorflow': '0.0'}), 'runtime differs'),
])
def test_a_record_of_another_procedure_is_refused_whatever_its_source(corpora, change, message):
    """The compatibility components are compared exactly, with or without a source-code
    difference beside them. A record that states no procedure version is not compatible."""
    calibration, _ = corpora
    for with_code in (False, True):
        def both(c):
            change(c)
            if with_code:
                _other_source(c)
        record, identity = _record_with(corpora, both)
        with pytest.raises(oi.IdentityError, match=message):
            oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42,
                            cfg=_config_for(corpora, 'session', identity), record=record,
                            required=REQUIRED)


def test_a_source_difference_does_not_admit_a_configuration_mismatch(corpora):
    """The configuration scope is still compared key by key when the procedure identity
    inside it is not: a record from other source code under another acquisition policy is
    refused at the key that differs."""
    calibration, _ = corpora
    record, identity = _record_with(corpora, _other_source)
    with pytest.raises(ValueError, match='post_discovery_budget_per_client|total_budget|sessions'):
        oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42,
                        cfg=_config_for(corpora, 'drain', identity), record=record,
                        required=REQUIRED)


def test_a_record_whose_components_do_not_reproduce_its_base_is_refused(corpora):
    """The record's own integrity: stored components that do not digest to its base are
    refused before any comparison."""
    calibration, _ = corpora
    record, identity = _record_with(corpora, _other_source)
    tampered = dict(record, components={**record['components'], 'anchor': 'edited'})
    with pytest.raises(ValueError, match='digest to'):
        oi.verify_entry(calibration.data, calibration.manifest, 'arrival', 42,
                        cfg=_config_for(corpora, 'session', identity), record=tampered,
                        required=REQUIRED)


def test_the_export_redirect_restores_every_module_even_one_first_imported_inside_it(tmp_path):
    """In a fresh interpreter, where `observation_protocol` has not been imported, the
    redirect still restores each module's own `SOURCE` on exit, so a later test reads the
    production export rather than a removed fixture's."""
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    script = (
        'import sys; sys.path.insert(0, sys.argv[1])\n'
        'import build_observation_data as b\n'
        'original = b.SOURCE\n'
        'import observation_fixture as of\n'
        'assert "observation_protocol" not in sys.modules\n'
        'with of.fixture_source(sys.argv[2]):\n'
        '    import observation_protocol as op\n'
        '    assert str(op.SOURCE) == sys.argv[2]\n'
        'import observation_identity as oi\n'
        'assert b.SOURCE == op.SOURCE == oi.SOURCE == original, (b.SOURCE, op.SOURCE, oi.SOURCE)\n')
    done = subprocess.run([sys.executable, '-c', script, str(root), str(tmp_path/'export')],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_producer_must_not_consume_a_record(corpora):
    calibration, _ = corpora
    with pytest.raises(oi.IdentityError, match='must not consume'):
        oi.verify_entry(calibration.data, calibration.manifest, 'calibration', 42,
                        required=REQUIRED, reserved_declared='45,46,47',
                        record={'base': 'anything'})


# ------------------------------------------------------------------ the two identities
def test_two_seeds_of_one_design_share_a_procedure_identity(corpora):
    """A record made at one seed is readable at another."""
    calibration, control = corpora
    a = oi.procedure_identity(calibration.data, calibration.manifest)[0]
    b = oi.procedure_identity(control.data, control.manifest)[0]
    assert a == b


def test_two_seeds_do_not_share_provenance(corpora):
    calibration, control = corpora
    a = oi.provenance(calibration.data, calibration.manifest)
    b = oi.provenance(control.data, control.manifest)
    assert a['seed'] != b['seed']
    assert a['manifest_sha256'] != b['manifest_sha256']
    assert a['files'] != b['files'], 'two seeds produced identical corpora'


def test_a_changed_design_does_not_share_a_procedure_identity(corpora):
    calibration, _ = corpora
    changed = dict(calibration.manifest, window_size=calibration.manifest['window_size']+1)
    assert (oi.procedure_identity(calibration.data, changed)[0]
            != oi.procedure_identity(calibration.data, calibration.manifest)[0])


def test_the_runtime_stack_is_part_of_the_identity(corpora):
    calibration, _ = corpora
    _, components = oi.procedure_identity(calibration.data, calibration.manifest)
    for package in ('numpy', 'pandas', 'scikit-learn', 'tensorflow', 'keras', 'flwr'):
        assert components['runtime'][package] != 'absent', f'{package} is not recorded'
    for module in ('observation_execution.py', 'build_observation_data.py',
                   'run_observation_annotated.py', 'model.py', 'knowledge.py'):
        assert components['code'][module], f'{module} is not in the procedure identity'
    assert 'run_observation_supervised.py' not in components['code'], (
        'the supervised reference consumes no record and must not invalidate one')


# ------------------------------------------------------------------ what the anchor covers
def test_an_altered_input_file_is_caught(corpora):
    calibration, _ = corpora
    target = calibration.data/'y0.npy'
    saved = target.read_bytes()
    y = np.load(target)
    try:
        np.save(target, np.roll(y, 1))
        with pytest.raises(oi.IdentityError, match='input identity mismatch'):
            oi.verify_files(calibration.data, calibration.manifest, REQUIRED)
    finally:
        target.write_bytes(saved)
    oi.verify_files(calibration.data, calibration.manifest, REQUIRED)


def test_an_unrecorded_file_in_the_corpus_is_caught(corpora):
    calibration, _ = corpora
    stray = calibration.data/'stray.npy'
    np.save(stray, np.zeros(3))
    try:
        with pytest.raises(oi.IdentityError, match='files the manifest does not record'):
            oi.verify_files(calibration.data, calibration.manifest, REQUIRED)
    finally:
        stray.unlink()


def test_a_required_input_absent_from_the_manifest_is_caught(corpora):
    calibration, _ = corpora
    manifest = json.loads(json.dumps(calibration.manifest))
    manifest['files'].pop('scaler.npz')
    with pytest.raises(oi.IdentityError, match='does not record required inputs'):
        oi.verify_files(calibration.data, manifest, REQUIRED)


def test_the_historical_bytes_are_reconciled_against_the_export(corpora):
    calibration, _ = corpora
    oi.reconcile_history(calibration.data, calibration.manifest)
    manifest = json.loads(json.dumps(calibration.manifest))
    manifest['clients'][0]['old_training_rows'] += 1
    with pytest.raises(oi.IdentityError, match='historical rows'):
        oi.reconcile_history(calibration.data, manifest)


# ------------------------------------------------------------------ the declared design
def test_the_configuration_derives_the_arrival_schedule_from_the_corpus(corpora):
    import observation_protocol as op
    calibration, _ = corpora
    design = calibration.design
    cfg = op.configuration(calibration.data, calibration.data.parent/'unused',
                           procedure_identity='fixed')
    stream = cfg['annotation']['stream']
    assert stream['window_size'] == design['window_size']
    assert stream['monitoring_rounds'] == design['observation_intervals']
    assert stream['initial_training_rounds'] == design['initial_training_rounds']
    assert cfg['num_rounds'] == design['final_round']
    for cls, onset, per in design['arrivals']:
        assert stream['arrivals'][onset][cls] == pytest.approx(per/design['window_size'])
    injection = cfg['config_fit']['adaptive_fedavg']['injection_rounds']
    assert injection == [onset+design['initial_training_rounds']
                         for _, onset, _ in sorted(design['arrivals'], key=lambda a: a[1])]


def test_the_window_count_is_checked_against_the_corpus_declaration(corpora):
    import observation_protocol as op
    calibration, _ = corpora
    roles = op.roles_for_client(calibration.data, 0)
    design = calibration.design
    assert len(roles['windows']) == design['observation_intervals']
    assert all(len(w) == design['window_size'] for w in roles['windows'].values())
    known = op.roles_for_client(calibration.data, 0, known_only=True)
    y = np.load(calibration.data/'y0.npy')
    streamed = np.concatenate(list(known['windows'].values()))
    assert set(np.unique(y[streamed])) <= set(design['initial_classes'])


def test_the_released_prefix_follows_the_declared_arrival_schedule(corpora):
    from build_observation_data import arriving_rows
    import run_observation_chronological as chrono
    calibration, _ = corpora
    design = chrono.stream_design(calibration.manifest)
    y = np.load(calibration.data/'y0.npy')
    with np.load(calibration.data/'roles0.npz') as roles:
        for rd in range(1, design['final_round']+1):
            rows, n = chrono.released_rows(
                roles['fit'], roles['windows'], rd,
                t0=design['initial_training_rounds'], lag=design['label_release_lag'])
            counts = np.bincount(y[rows], minlength=8)
            for cls, _, _ in design['arrivals']:
                assert counts[cls] == arriving_rows(design, cls, n), (
                    f'round {rd}: class {cls} released {counts[cls]}, '
                    f'design says {arriving_rows(design, cls, n)}')


# --------------------------------------------- the boundary between the two identities
#
# The rule these encode: the procedure identity answers whether the computation and the
# acquisition behaviour are the same, and the verification identity records which checks
# interpreted the run. Checker maintenance must not invalidate a scientific artefact, and a
# behavioural change must still invalidate a record. Both directions, so the boundary
# cannot drift either way unnoticed.
BEHAVIOURAL = ('acquisition_sessions.py', 'lifecycle.py', 'client.py', 'annotation.py',
               'improved_server.py', 'observation_protocol.py', 'model.py',
               'observation_design.py', 'build_observation_data.py', 'design_base_observation.py')
CHECKERS = ('observation_identity.py', 'calibration_compat.py')


def _identities(corpora):
    calibration, _ = corpora
    return (oi.procedure_identity(calibration.data, calibration.manifest)[0],
            oi.verification_identity())


def _with_altered(monkeypatch, name):
    """Hash one file differently, leaving every other file alone."""
    real = oi.sha
    monkeypatch.setattr(oi, 'sha', lambda p: 'altered' if Path(p).name == name else real(p))


@pytest.mark.parametrize('name', CHECKERS)
def test_a_checker_only_change_moves_the_verification_identity_alone(corpora, monkeypatch, name):
    """A rule about what may be compared cannot alter a label the detector sees, so it must
    not invalidate a record."""
    procedure, verification = _identities(corpora)
    _with_altered(monkeypatch, name)
    after_procedure, after_verification = _identities(corpora)
    assert after_procedure == procedure, f'editing {name} invalidated calibration records'
    assert after_verification != verification, f'editing {name} left no trace in provenance'


@pytest.mark.parametrize('name', BEHAVIOURAL)
def test_a_behavioural_change_still_moves_the_procedure_identity(corpora, monkeypatch, name):
    """The other direction. Acquisition, lifecycle, client and configuration behaviour must
    still invalidate a record, or the binding means nothing."""
    procedure, verification = _identities(corpora)
    _with_altered(monkeypatch, name)
    after_procedure, after_verification = _identities(corpora)
    assert after_procedure != procedure, f'editing {name} did not invalidate records'
    assert after_verification == verification, f'{name} leaked into the verification digest'


def test_the_two_file_lists_are_disjoint_and_complete():
    """A file in both would invalidate records on a checker edit. A file in neither would
    change behaviour with nothing recording it."""
    assert not set(oi.PROCEDURE_CODE_FILES) & set(oi.VERIFICATION_CODE_FILES)
    for name in BEHAVIOURAL:
        assert name in oi.PROCEDURE_CODE_FILES, f'{name} defines behaviour and is unbound'
    for name in CHECKERS:
        assert name in oi.VERIFICATION_CODE_FILES, f'{name} checks and is not recorded'
    for name in set(oi.PROCEDURE_CODE_FILES) | set(oi.VERIFICATION_CODE_FILES):
        assert (Path(__file__).resolve().parents[1]/name).exists(), f'{name} is listed and absent'


def test_the_compatibility_rule_lives_outside_the_procedure_identity():
    """`validate_calibration` lives in a verification file, not in the behavioural module."""
    import calibration_compat
    assert Path(calibration_compat.__file__).name in oi.VERIFICATION_CODE_FILES
    import observation_protocol
    assert not hasattr(observation_protocol, 'validate_calibration'), (
        'the checker is in the behavioural module')


def test_a_run_records_both_identities(corpora):
    calibration, _ = corpora
    entry = oi.verify_entry(calibration.data, calibration.manifest, 'reference', 42,
                            required=REQUIRED)
    assert len(entry['procedure_identity']) == 64
    assert len(entry['verification_identity']) == 64
    assert entry['procedure_identity'] != entry['verification_identity']


# Modules the bound files import, directly or transitively, that are in neither identity
# list. Pinned exactly, so a module added to the runner's import graph and forgotten fails
# this test rather than silently changing behaviour with nothing recording it.
#
# They are reachable through `client.py` and `improved_server.py`: `partition_data`,
# `smote_utils`, `continual_learning`, `anomaly_detection`, `threat_confirmation` and the
# utilities they use.
UNLISTED_REACHABLE = {
    'anomaly_detection.py', 'continual_learning.py', 'drift_stats.py',
    'feature_selection.py', 'logs_utils.py', 'memory_utils.py', 'partition_data.py',
    'smote_utils.py', 'system_monitor.py', 'threat_confirmation.py', 'threat_discovery.py',
}


def _reachable_project_modules():
    """Every project module the identity-bound files import, directly or transitively."""
    import ast
    root = Path(__file__).resolve().parents[1]
    local = {p.stem: p.name for p in root.glob('*.py')}
    local['includes.mapping'] = 'includes/mapping.py'
    listed = set(oi.PROCEDURE_CODE_FILES) | set(oi.VERIFICATION_CODE_FILES)
    seen, frontier = set(), list(listed)
    while frontier:
        name = frontier.pop()
        path = root/name
        if name in seen or not path.exists():
            continue
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module
                     else [])
            for module in names:
                found = local.get(module) or local.get(module.split('.')[0])
                if found and found not in seen:
                    frontier.append(found)
    return seen, listed


def test_no_module_joins_the_import_graph_without_a_decision():
    """The file lists are hand-maintained, so a new behavioural module can be forgotten.

    The lists cannot discover that on their own. This walks the import graph from the bound
    files and pins what is reachable but unlisted, so adding a module to the runner's reach
    without deciding which identity it belongs to fails here.
    """
    seen, listed = _reachable_project_modules()
    unlisted = seen - listed
    added = sorted(unlisted - UNLISTED_REACHABLE)
    removed = sorted(UNLISTED_REACHABLE - unlisted)
    assert not added, (
        f'{added} became reachable from the identity-bound files and is in neither list. '
        'Decide whether each defines behaviour, and add it to PROCEDURE_CODE_FILES or to '
        'VERIFICATION_CODE_FILES, or record it here with a reason.')
    assert not removed, (
        f'{removed} is not reachable or has been listed; drop it from '
        'UNLISTED_REACHABLE so the record stays a statement about the present.')


@pytest.mark.realdata
def test_the_fixture_configuration_is_the_production_export_s():
    """A fixture export carries the production export's run configuration, with the data
    path and the output directory neutral; `observation_protocol.configuration` overwrites
    both in every run."""
    import yaml
    production = of.PRODUCTION_EXPORT/'inputs/source/config.yaml'
    if not production.is_file():
        pytest.skip('the production export is not on this machine')
    real = yaml.safe_load(production.read_text())
    tracked = yaml.safe_load(of.FIXTURE_CONFIG.read_text())
    for cfg in (real, tracked):
        cfg.pop('data_path')
        cfg['hydra']['runtime'].pop('output_dir')
    assert tracked == real


