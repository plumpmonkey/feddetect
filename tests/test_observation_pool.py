"""The annotated arm's per-client step run through the process pool.

The step is the module-level `run_observation_annotated.client_step`, which the serial
backend calls in this process in cid order and the pooled backend calls in a worker, and
`ClientExecutor` chooses between them. These are the narrow checks that say which part
broke when it does: the payload crosses a process boundary, the declared backend follows
the worker count, the default is serial, and the scope rule holds in both directions.

The comparison that establishes the pool's equivalence is a whole run against a whole run,
not a unit test. `test_a_pooled_calibration_leaves_the_serial_run_s_artefacts` is that
comparison at pytest scale, on the calibration producer; stage 16 of
`preflight_observation.py` is the same comparison over the producer and the session
arrival together, with every artefact each leaves.

A further section covers the runtime the comparison relies on, which the runner checks
when it starts.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import observation_execution as ex  # noqa: E402
import observation_fixture as of  # noqa: E402
import observation_protocol as op  # noqa: E402
import run_observation_annotated as annotated  # noqa: E402
import set_alarm_k  # noqa: E402
from preflight_observation import IGNORED_KEYS, compare_runs, json_diff  # noqa: E402


pytestmark = pytest.mark.usefixtures('fixture_configuration')

# ------------------------------------------------------------------ the declared backend
def test_the_annotated_arm_declares_the_pooled_backend_and_defaults_to_serial():
    """The two keys `started.json` records through `**execution`, from the arm's own default
    and from a worker count a caller gives it."""
    assert annotated.ANNOTATED_WORKERS == 1
    assert ex.execution_settings(annotated.ANNOTATED_WORKERS) == {
        'execution_backend': 'serial_production_annotation_core', 'concurrent_clients': 1}
    pooled = ex.execution_settings(3)
    assert pooled['execution_backend'] == 'process_pool_production_annotation_core'
    assert pooled['concurrent_clients'] == 3
    # The bound is the executor's, and the arm inherits it rather than keeping its own.
    with pytest.raises(ValueError, match='between 1 and'):
        ex.execution_settings(ex.MAX_WORKERS+1)


def test_the_client_body_is_reachable_by_name_in_a_fresh_interpreter():
    """A spawned worker re-imports the module rather than inheriting the parent's memory,
    so the body and its setup have to be module-level functions of an importable module."""
    import importlib
    module = importlib.import_module('run_observation_annotated')
    for name in ('client_setup', 'client_step'):
        fn = getattr(module, name)
        assert fn.__module__ == 'run_observation_annotated' and fn.__qualname__ == name


# ------------------------------------------------------------------ the payload
def _round_payload(tmp_path):
    """A round payload built the way `_run` builds one: the configuration the server hands
    the clients, the round's aggregate weights, the known set and mapping, and a copy of
    the server's knowledge state."""
    import copy
    from omegaconf import OmegaConf
    import improved_server as server
    from model import load_model
    (tmp_path/'manifest.json').write_text('{}')
    cfg = op.configuration(tmp_path, tmp_path/'run', known_only=True,
                           procedure_identity='fixed', role='calibration')
    ocfg = OmegaConf.create(cfg)
    server._initialize_anomaly_detection(ocfg)
    state = server._client_knowledge_state
    known = list(state.trained_specific_classes)
    model = load_model(46, state.model_architecture_classes, .001,
                       has_other_class=state.has_other_class)
    return {'round': 4, 'weights': model.get_weights(),
            'fit_config': server.get_on_fit_config(ocfg.config_fit)(4),
            'known': known,
            'mapping': {int(c): int(state.get_model_class(c)) for c in known},
            'knowledge': copy.deepcopy(state), 'watch': None}


def test_the_round_payload_and_the_setup_payload_cross_a_process_boundary(tmp_path):
    """Everything the step is given has to pickle: the round payload, including the
    knowledge state and the fit configuration, and the setup payload."""
    payload = _round_payload(tmp_path)
    back = pickle.loads(pickle.dumps(payload))
    assert back['round'] == payload['round']
    assert back['known'] == payload['known'] and back['mapping'] == payload['mapping']
    assert back['fit_config'] == payload['fit_config']
    for a, b in zip(payload['weights'], back['weights']):
        assert np.array_equal(a, b)
    original, restored = payload['knowledge'], back['knowledge']
    assert restored.class_mapping == original.class_mapping
    assert restored.trained_specific_classes == original.trained_specific_classes
    assert restored.model_architecture_classes == original.model_architecture_classes
    assert restored.has_other_class == original.has_other_class
    assert restored is not original
    setup = {'data': str(tmp_path), 'output': str(tmp_path/'run'), 'seed': 42,
             'known_only': True, 'release_lag': 1, 'initial_rounds': 1, 'total_budget': 100,
             'num_classes': 8, 'clients': 10, 'worker_process': True}
    assert pickle.loads(pickle.dumps(setup)) == setup


# ------------------------------------------------------------------ the whole-run comparison
def _fixture_record(run_dir, final, out):
    """Derive a calibration record from a producer run, as the preflight does."""
    started = json.loads((run_dir/'started.json').read_text())
    saved = sys.argv
    sys.argv = ['set_alarm_k.py', str(run_dir), '--write', '--output', str(out),
                '--base', started['base'], '--code', started['code_identity'],
                '--seeds', '42', '--reserved-seeds', '45,46,47', '--alpha', '0.5',
                '--partition', 'STRATIFIED', '--rounds', str(final), '--clients', '10']
    try:
        set_alarm_k.main()
    finally:
        sys.argv = saved
    record, why = set_alarm_k.select_validated(str(out))
    assert record is not None, why
    return record


def _equivalence(work):
    """Both runs and the comparison, with the parent's own TensorFlow configuration beside
    the result.

    Module level, so the subprocess below reaches it by name. A real run configures
    TensorFlow for CPU and two threads as the first thing `_run` does, and each worker does
    the same in `client_setup`, so the parent and the workers compute alike. Under pytest
    another test may have initialised TensorFlow first, and then `configure_tf` cannot
    take the GPU away or set the thread counts: the parent would fit on the GPU with
    the default thread counts while the spawned workers fit on two CPU threads, and the two
    runs would differ in the last bits of every weight for that reason and no other. The
    subprocess is how this test gets the configuration a real run has.
    """
    import tensorflow as tf
    work = Path(work)
    fixture = of.build_fixture(work, seed=42, name='data42')
    final = int(fixture.manifest['final_round'])
    serial, pooled = work/'runs/serial', work/'runs/pooled'
    with of.fixture_source(fixture.export):
        annotated.run(fixture.data, serial, calibration=None, seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session')
        annotated.run(fixture.data, pooled, calibration=None, seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session', workers=3)
        serial_record = _fixture_record(serial, final, work/'alarm-serial.txt')
        pooled_record = _fixture_record(pooled, final, work/'alarm-pooled.txt')
    differences, dropped = compare_runs(serial, pooled)
    return {
        'differences': differences, 'dropped': sorted(dropped),
        'parent_intra_op_threads': tf.config.threading.get_intra_op_parallelism_threads(),
        'parent_gpus': len(tf.config.get_visible_devices('GPU')),
        'parent_pid': os.getpid(),
        'serial_started': json.loads((serial/'started.json').read_text()),
        'pooled_started': json.loads((pooled/'started.json').read_text()),
        'pooled_complete': json.loads((pooled/'complete.json').read_text()),
        'pooled_pids': sorted({json.loads((pooled/f'r01-c{cid}.json').read_text())['pid']
                               for cid in range(10)}),
        'serial_machine': (serial/'machine.txt').read_text(),
        'pooled_machine': (pooled/'machine.txt').read_text(),
        'records': [serial_record, pooled_record]}


# Run in its own interpreter so that TensorFlow is configured before it is initialised,
# which is the premise the comparison rests on and which pytest cannot guarantee.
_EQUIVALENCE_DRIVER = '\n'.join([
    'import json, sys',
    "sys.path.insert(0, 'tests')",
    "sys.path.insert(0, '.')",
    'from training import configure_tf',
    'configure_tf()',
    'from test_observation_pool import _equivalence',
    "print('RESULT ' + json.dumps(_equivalence(sys.argv[1])), flush=True)",
])


def test_a_pooled_calibration_leaves_the_serial_run_s_artefacts(tmp_path):
    """The equivalence check at pytest scale: one fixture calibration serially and one
    under three workers, on the same corpus, seed and policy, compared artefact by
    artefact. About three minutes for the two runs, in a subprocess.

    The backend is in the calibration scope, so the pooled run derives its own record
    rather than reading the serial one; that the two records agree on every field but the
    ones naming the run and the scope is part of the result, since the thresholds are read
    off the calibration's own statistics. Stage 16 of the preflight runs the same
    comparison over the session arrival as well.
    """
    import subprocess
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', _EQUIVALENCE_DRIVER, str(tmp_path)],
                            cwd=root, capture_output=True, text=True, timeout=2400)
    assert result.returncode == 0, result.stdout[-3000:] + '\n' + result.stderr[-3000:]
    lines = [line for line in result.stdout.splitlines() if line.startswith('RESULT ')]
    assert lines, result.stdout[-3000:]
    out = json.loads(lines[-1][len('RESULT '):])

    # The premise: the parent computed the way the workers do. A failure here is a
    # misconfigured process, not a difference in what the annotation core decided.
    assert out['parent_intra_op_threads'] == 2 and out['parent_gpus'] == 0, out

    assert out['serial_started']['execution_backend'] == 'serial_production_annotation_core'
    assert out['serial_started']['concurrent_clients'] == 1
    assert out['pooled_started']['execution_backend'] == 'process_pool_production_annotation_core'
    assert out['pooled_started']['concurrent_clients'] == 3
    assert len(out['pooled_pids']) > 1, out['pooled_pids']
    assert out['parent_pid'] not in out['pooled_pids']
    assert out['pooled_complete']['peak_tree_processes'] >= 2

    # Each run records what it computed under, and names the backend it used in its own
    # provenance.
    assert out['serial_started']['tensorflow'] == annotated.EXPECTED_TF
    assert out['pooled_started']['tensorflow'] == annotated.EXPECTED_TF
    assert 'overrides=serial_observation20\n' in out['serial_machine']
    assert 'overrides=pool3_observation20\n' in out['pooled_machine']

    assert out['differences'] == [], out['differences'][:5]
    assert set(out['dropped']) == set(IGNORED_KEYS), (
        'the comparison met a different set of timing and process keys than it declares; '
        'the ignore list is stale or an artefact is missing')

    # `date` may or may not move, two records written in one second sharing it; `runs`
    # names the run directory. Every field that is a property of the statistics, the two
    # thresholds and the two maxima included, has to be identical.
    serial_record, pooled_record = out['records']
    moved = [k for k in sorted(set(serial_record) | set(pooled_record))
             if serial_record.get(k) != pooled_record.get(k)]
    assert set(moved) - {'date', 'runs'} == {'scope'}, moved
    for field in ('alarm_tau', 'stream_scores', 'alpha', 'rank', 'k'):
        assert serial_record[field] == pooled_record[field], field
    assert sorted(k for k, _, _ in set_alarm_k.scope_diff(
        json.loads(serial_record['scope']), json.loads(pooled_record['scope']))) == [
        'concurrent_clients', 'execution_backend']


def test_the_serial_default_is_unchanged(tmp_path):
    """A caller who asks for no worker count gets the serial backend, in the signature, in
    the configuration and in the scope the record is keyed by. The run-level form of this
    is the `started.json` read in the comparison above."""
    import inspect
    assert inspect.signature(annotated.run).parameters['workers'].default == 1
    (tmp_path/'manifest.json').write_text('{}')
    cfg = op.configuration(tmp_path, tmp_path/'run', known_only=True, procedure_identity='fixed',
                           workers=annotated.ANNOTATED_WORKERS, role='calibration')
    assert cfg['execution_backend'] == 'serial_production_annotation_core'
    assert cfg['concurrent_clients'] == 1
    assert set_alarm_k.calibration_scope(cfg)['execution_backend'] == \
        'serial_production_annotation_core'


# ------------------------------------------------------------------ the scope rule
# As a record read off disk looks: components that digest to its base, and a scope naming
# the same procedure. `calibration_compat.require_observation_record` checks all three.
COMPONENTS = {'anchor': 'a', 'code': {'client.py': 'c'}, 'corpus': {'m': 'h'},
              'design': {'num_classes': 8}, 'runtime': {'tf': '2'},
              'test_population': {'labels': 'export'},
              'procedure_version': annotated.observation_identity.PROCEDURE_VERSION}
IDENTITY = annotated.observation_identity.components_digest(COMPONENTS)


def _scope_for(workers, data, tmp_path):
    cfg = op.configuration(data, tmp_path/'run', known_only=True, procedure_identity=IDENTITY,
                           workers=workers, role='control')
    return cfg, set_alarm_k.calibration_scope(cfg)


def test_a_record_is_refused_across_the_backend_in_both_directions(tmp_path):
    """The backend stays in the calibration scope, so each arm is calibrated for itself.
    `test_observation_execution` checks the serial record against a pooled run; this adds
    the other direction, and that the worker count alone is enough to refuse."""
    import calibration_compat as cc
    (tmp_path/'manifest.json').write_text('{}')
    serial_cfg, serial_scope = _scope_for(1, tmp_path, tmp_path)
    pooled_cfg, pooled_scope = _scope_for(3, tmp_path, tmp_path)
    wider_cfg, _ = _scope_for(8, tmp_path, tmp_path)

    def record_of(scope):
        # As a record read off disk looks: the components its runs wrote, digesting to its
        # base, and a scope naming the same procedure.
        return {'base': IDENTITY, 'scope': json.dumps(scope),
                'status': 'validated', 'components': COMPONENTS,
                'recipe': 'conformal', 'alarm_tau': '-2.0', 'alpha': '0.5', 'rank': '1', 'k': '1', 'achieved': '0.5', 'stream_scores': '-2.0', 'seeds': '42',
                'reserved': '45,46,47', 'partition': 'STRATIFIED', 'rounds': '9',
                'clients': '10', 'code': 'c', 'runs': '1', 'condition': 'fixture-stratified10',
                'num_classes': '8', 'feedback': 'observational'}

    assert cc.validate_calibration(record_of(pooled_scope), pooled_cfg, COMPONENTS) == []
    # Both execution keys move together between the two backends, and `scope_diff` reports
    # the first it reaches, so the refusal is matched on the pair rather than on one name.
    with pytest.raises(ValueError, match='scope differs at (execution_backend|concurrent_clients)'):
        cc.validate_calibration(record_of(pooled_scope), serial_cfg, COMPONENTS)
    with pytest.raises(ValueError, match='scope differs at (execution_backend|concurrent_clients)'):
        cc.validate_calibration(record_of(serial_scope), pooled_cfg, COMPONENTS)
    # A pool of another size is another scope on its own, with the same backend name.
    with pytest.raises(ValueError, match='scope differs at concurrent_clients'):
        cc.validate_calibration(record_of(pooled_scope), wider_cfg, COMPONENTS)
    assert 'execution_backend' not in set_alarm_k.SCOPE_EXCLUDED
    assert 'concurrent_clients' not in set_alarm_k.SCOPE_EXCLUDED


# ------------------------------------------------------- the runtime premise
# `configure_tf` catches the refusal it gets from a TensorFlow that is already initialised,
# so a run started from such a process would fit on another device or with another thread
# count, produce different weights, and still declare the same backend and the same
# calibration scope. The parent and every worker check what they ended up with. Each case
# runs in its own interpreter, because the condition is a property of a process and cannot
# be set up twice in one.
_PREMISE_DRIVER = '\n'.join([
    'import json, os, sys',
    "sys.path.insert(0, 'tests')",
    "sys.path.insert(0, '.')",
    "os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')",
    'mode = sys.argv[1]',
    'import tensorflow as tf',
    "if mode != 'fresh':",
    "    n = 2 if mode == 'compatible' else 1",
    '    tf.config.threading.set_intra_op_parallelism_threads(n)',
    '    tf.config.threading.set_inter_op_parallelism_threads(n)',
    '    try:',
    "        tf.config.set_visible_devices([], 'GPU')",
    '    except RuntimeError:',
    '        pass',
    '    tf.constant(0.0) + 1          # initialise the context, as another caller would',
    'import run_observation_annotated as annotated',
    'from training import configure_tf',
    'configure_tf()',
    'out = {}',
    'try:',
    "    out['settings'] = annotated.require_configured_tf('the annotated arm')",
    "    out['refused'] = False",
    'except RuntimeError as exc:',
    "    out['refused'] = True",
    "    out['error'] = str(exc)",
    "    out['settings'] = annotated.tf_settings()",
    "print('RESULT ' + json.dumps(out), flush=True)",
])


def _premise(mode):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', _PREMISE_DRIVER, mode], cwd=root,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    line = [l for l in result.stdout.splitlines() if l.startswith('RESULT ')][-1]
    return json.loads(line[len('RESULT '):])


def test_a_fresh_process_satisfies_the_runtime_premise():
    """`configure_tf` reaches an uninitialised TensorFlow, and the check passes on what it
    set: CPU only, both thread pools at two. About twenty seconds."""
    out = _premise('fresh')
    assert out['refused'] is False, out
    assert out['settings'] == {'intra_op_threads': 2, 'inter_op_threads': 2, 'visible_gpus': 0}


def test_a_process_already_initialised_with_the_required_settings_passes():
    """What is checked is the settings a process ended up with, not how it reached them, so
    a caller that configured TensorFlow itself and then used it is accepted. About twenty
    seconds."""
    out = _premise('compatible')
    assert out['refused'] is False, out
    assert out['settings'] == {'intra_op_threads': 2, 'inter_op_threads': 2, 'visible_gpus': 0}


def test_a_process_initialised_with_other_thread_counts_is_refused():
    """TensorFlow initialised at one intra-op and one inter-op thread,
    after which `configure_tf` returns normally and both settings stay at one. Both counts
    are named in the refusal, which tells the caller what to do. About twenty seconds."""
    out = _premise('incompatible')
    assert out['refused'] is True, out
    assert out['settings']['intra_op_threads'] == 1 and out['settings']['inter_op_threads'] == 1
    assert 'intra_op_threads is 1' in out['error'] and 'inter_op_threads is 1' in out['error']
    assert 'fresh interpreter' in out['error'] and 'configure_tf' in out['error']


_PREMISE_RUN_DRIVER = '\n'.join([
    'import json, os, sys',
    "sys.path.insert(0, 'tests')",
    "sys.path.insert(0, '.')",
    "os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')",
    'import tensorflow as tf',
    'tf.config.threading.set_intra_op_parallelism_threads(1)',
    'tf.config.threading.set_inter_op_parallelism_threads(1)',
    'tf.constant(0.0) + 1',
    'from pathlib import Path',
    'import observation_fixture as of',
    'import run_observation_annotated as annotated',
    'work = Path(sys.argv[1])',
    'fixture = of.build_fixture(work, seed=42)',
    "out = work/'runs/incompatible'",
    "res = {'raised': None}",
    'with of.fixture_source(fixture.export):',
    '    try:',
    "        annotated.run(fixture.data, out, calibration=None, seed=42, role='calibration',",
    "                      reserved_seeds='45,46,47', acquisition='session')",
    '    except BaseException as exc:',
    "        res['raised'] = f'{type(exc).__name__}: {exc}'",
    "res['complete'] = (out/'complete.json').is_file()",
    "res['rounds'] = len(list(out.glob('r??-aggregate.json')))",
    "res['writable'] = all(os.access(fixture.data/f'x{c}.npy', os.W_OK) for c in range(10))",
    "print('RESULT ' + json.dumps(res), flush=True)",
])


def test_the_runner_refuses_an_incompatible_process_before_it_fits_anything(tmp_path):
    """The refusal reaches the runner's own entry, not only the helper: an incompatible
    process gets no round, and the corpus it was pointed at is left writable, the refusal
    coming before the inputs are frozen. Seconds: nothing is fitted."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', _PREMISE_RUN_DRIVER, str(tmp_path)], cwd=root,
                            capture_output=True, text=True, timeout=1200)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    out = json.loads([l for l in result.stdout.splitlines()
                      if l.startswith('RESULT ')][-1][len('RESULT '):])
    assert out['raised'] and out['raised'].startswith('RuntimeError'), out
    assert 'intra_op_threads is 1' in out['raised'], out['raised']
    assert out['rounds'] == 0 and out['complete'] is False, out
    assert out['writable'] is True, 'the corpus was frozen before the premise was checked'


def test_the_run_records_the_settings_it_computed_under(tmp_path):
    """Provenance beside the refusal: what a run computed under is readable afterwards
    rather than inferred from the fact that it was not refused."""
    assert annotated.EXPECTED_TF == {'intra_op_threads': 2, 'inter_op_threads': 2,
                                     'visible_gpus': 0}
    assert annotated.tf_settings() == annotated.EXPECTED_TF, (
        'the test session is not configured as a run is; see tests/conftest.py')
    # `started.json` carries it for every run, read here off the fixture calibration the
    # equivalence test leaves behind is not possible across tests, so the field is checked
    # where it is written: the key is in the record the runner builds.
    source = (Path(__file__).resolve().parents[1]/'run_observation_annotated.py').read_text()
    assert "'tensorflow': tensorflow," in source


# ------------------------------------------------------- the comparison's own reach
def test_the_comparator_compares_key_sets_at_every_level():
    """Key sets are compared whole, at every level, so a nested ignored field written by one
    run only is a difference; only the values of ignored fields are skipped."""
    for first, second, expected in (
            ({'a': {'b': 1, 'pid': 7}}, {'a': {'b': 1}}, "f.json.a: keys ['pid'] are in one run only"),
            ({'fit_seconds': 1.0, 'x': 2}, {'x': 2}, "f.json: keys ['fit_seconds'] are in one run only"),
            ({'a': {'b': 1}}, {'a': {'b': 2}}, 'f.json.a.b: 1 against 2'),
            ([{'x': 1}], [{'x': 2}], 'f.json[0].x: 1 against 2'),
            ({'a': [1, 2]}, {'a': [1]}, 'f.json.a: 2 entries against 1')):
        diffs, dropped = [], set()
        json_diff(first, second, 'f.json', diffs, dropped)
        assert diffs == [expected], (first, second, diffs)
    # The value of an ignored field is still skipped, wherever it sits.
    diffs, dropped = [], set()
    json_diff({'a': {'pid': 7}}, {'a': {'pid': 9}}, 'f.json', diffs, dropped)
    assert diffs == [] and dropped == {'pid'}
