"""The execution backend, run-directory logging, and what a changed backend does to a record.

The preflight exercises these through whole runs. These are the narrow checks that say
which part broke when it does: process isolation, result ordering, failure accounting,
the tee, and the refusal of a calibration record produced under a different backend.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration_compat as cc

import observation_execution as ex  # noqa: E402
import observation_identity as oi  # noqa: E402


pytestmark = pytest.mark.usefixtures('fixture_configuration')


# ------------------------------------------------------------------ worker bodies
# Module level and importable by name: the pool starts its workers with 'spawn', which
# re-imports this module rather than inheriting the parent's memory.
_PARENT_ONLY = {'set_in_parent': True}


def setup_counting(payload):
    return {'setup_calls': 1, **(payload or {})}


def body_identity(state, cid, payload):
    return {'cid': cid, 'pid': os.getpid(), 'payload': payload, 'state': state}


def body_sees_parent_globals(state, cid, payload):
    return dict(_PARENT_ONLY)


def body_raises(state, cid, payload):
    if cid == payload['boom']:
        raise RuntimeError(f'induced failure in client {cid}')
    return {'cid': cid}


def setup_raises(payload):
    raise RuntimeError('induced initializer failure')


def body_exits(state, cid, payload):
    os._exit(17)


def body_logs(state, cid, payload):
    print(f'worker {cid} stdout', flush=True)
    print(f'worker {cid} stderr', file=sys.stderr, flush=True)


def test_worker_python_output_reaches_the_run_log(tmp_path):
    path = tmp_path/'stdout.log'
    with ex.ClientExecutor(2, log_path=path) as executor:
        executor.map(body_logs, [0, 1], [None, None])
    text = path.read_text()
    for cid in (0, 1):
        assert f'worker {cid} stdout' in text and f'worker {cid} stderr' in text


@pytest.mark.parametrize('setup,body', [(setup_raises, body_identity), (None, body_exits)])
def test_worker_death_aborts_without_hanging_or_leaking(setup, body):
    import subprocess
    # An outer timeout makes a lost Pool result a test failure rather than a stuck suite.
    script = '''
import sys
sys.path.insert(0, 'tests')
from test_observation_execution import *
if __name__ == '__main__':
    executor = ex.ClientExecutor(2, setup=SETUP)
    processes = executor._processes
    try:
        executor.map(BODY, [0, 1], [None, None])
    except RuntimeError as exc:
        assert 'worker exited' in str(exc), str(exc)
    else:
        raise AssertionError('worker failure was lost')
    assert executor.pool is None
    assert all(not p.is_alive() for p in processes)
'''.replace('SETUP', setup.__name__ if setup else 'None').replace('BODY', body.__name__)
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize('cids,payloads', [([0, 1], [None]), ([0], [None, None]),
                                        ([0, 0], [None, None])])
def test_incomplete_or_duplicate_round_is_refused(workers, cids, payloads):
    with ex.ClientExecutor(workers) as executor:
        with pytest.raises(ValueError, match='exactly one payload'):
            executor.map(body_identity, cids, payloads)


def test_serial_executors_own_their_setup_state():
    with ex.ClientExecutor(1, setup_payload='first') as first:
        with ex.ClientExecutor(1, setup_payload='second') as second:
            assert first.map(body_identity, [0], [None])[0]['state'] == 'first'
            assert second.map(body_identity, [0], [None])[0]['state'] == 'second'


def body_seeded_draw(state, cid, payload):
    from seeding import seed_everything
    seed_everything(payload['seed'], offset=cid)
    return float(np.random.default_rng(payload['seed']+cid).normal())


# ------------------------------------------------------------------ declared settings
def test_execution_settings_names_the_backend():
    assert ex.execution_settings(1) == {
        'execution_backend': 'serial_production_annotation_core', 'concurrent_clients': 1}
    assert ex.execution_settings(4)['execution_backend'] == 'process_pool_production_annotation_core'
    assert ex.execution_settings(4)['concurrent_clients'] == 4


@pytest.mark.parametrize('workers', [0, -1, ex.MAX_WORKERS+1])
def test_execution_settings_refuses_a_worker_count_outside_the_bound(workers):
    with pytest.raises(ValueError, match='between 1 and'):
        ex.execution_settings(workers)


# ------------------------------------------------------------------ ordering and isolation
def test_serial_runs_in_this_process_and_returns_cid_order():
    with ex.ClientExecutor(1, setup=setup_counting, setup_payload={'k': 'v'}) as executor:
        out = executor.map(body_identity, range(5), [{'i': i} for i in range(5)])
    assert [r['cid'] for r in out] == list(range(5))
    assert {r['pid'] for r in out} == {os.getpid()}
    assert out[0]['state']['k'] == 'v'


def test_pool_returns_cid_order_however_the_workers_finish():
    with ex.ClientExecutor(3, setup=setup_counting, setup_payload={'k': 'v'}) as executor:
        out = executor.map(body_identity, range(8), [{'i': i} for i in range(8)])
    assert [r['cid'] for r in out] == list(range(8)), (
        'aggregation order must not depend on which worker finished first')
    assert [r['payload']['i'] for r in out] == list(range(8))


def test_pool_runs_clients_in_separate_processes():
    with ex.ClientExecutor(3) as executor:
        out = executor.map(body_identity, range(6), [None]*6)
    pids = {r['pid'] for r in out}
    assert len(pids) > 1, f'every client ran in one process: {pids}'
    assert os.getpid() not in pids, 'a client ran in the parent process'


def test_a_worker_does_not_inherit_parent_state():
    """A worker is a spawned process, not a thread, and does not share the parent's globals.

    Each client reseeds the global RNGs and TensorFlow's global seed. A spawned process
    rebuilds its module state on import, so a mutation made in the parent after import is
    not visible to a worker.
    """
    _PARENT_ONLY['mutated_after_import'] = True
    try:
        with ex.ClientExecutor(2) as executor:
            out = executor.map(body_sees_parent_globals, range(2), [None]*2)
    finally:
        _PARENT_ONLY.pop('mutated_after_import')
    for r in out:
        assert 'mutated_after_import' not in r, 'a worker saw the parent\'s later mutation'
        assert r['set_in_parent'] is True, 'a worker did not import the module state'


def test_client_seeding_is_per_client_under_both_backends():
    payload = [{'seed': 42}]*4
    with ex.ClientExecutor(1) as executor:
        serial = executor.map(body_seeded_draw, range(4), payload)
    with ex.ClientExecutor(3) as executor:
        pooled = executor.map(body_seeded_draw, range(4), payload)
    assert serial == pooled, 'the backend changed a client\'s draw'
    assert len(set(serial)) == 4, 'clients drew the same value, so the offset is not applied'


# ------------------------------------------------------------------ failure accounting
def test_a_failing_client_propagates_and_is_not_silently_dropped():
    with pytest.raises(RuntimeError, match='induced failure in client 2'):
        with ex.ClientExecutor(3) as executor:
            executor.map(body_raises, range(5), [{'boom': 2}]*5)


def test_a_failing_client_propagates_under_serial_too():
    with pytest.raises(RuntimeError, match='induced failure in client 0'):
        with ex.ClientExecutor(1) as executor:
            executor.map(body_raises, range(3), [{'boom': 0}]*3)


def test_the_pool_is_torn_down_after_a_failure():
    executor = ex.ClientExecutor(2)
    with pytest.raises(RuntimeError):
        executor.map(body_raises, range(4), [{'boom': 3}]*4)
    assert executor.pool is None, 'the pool outlived the failure that closed it'
    executor.close()


# ------------------------------------------------------------------ the run-directory tee
def test_tee_writes_the_run_directory_copy_and_leaves_stdout_alone(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'stdout.log'
        with ex.Tee(path):
            print('ROUND 1 COMPLETE')
            print('a warning', file=sys.stderr)
        text = path.read_text()
    assert 'ROUND 1 COMPLETE' in text
    assert 'a warning' in text
    captured = capsys.readouterr()
    assert 'ROUND 1 COMPLETE' in captured.out, 'the original stream stopped receiving output'


def test_tee_captures_the_traceback_of_a_failure():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'stdout.log'
        with pytest.raises(ValueError):
            with ex.Tee(path):
                print('ROUND 1 started')
                raise ValueError('induced failure')
        text = path.read_text()
    assert 'ROUND 1 started' in text
    assert 'induced failure' in text, 'a failed run\'s traceback did not reach its own log'
    assert 'Traceback' in text


def test_tee_restores_the_streams():
    out, err = sys.stdout, sys.stderr
    with tempfile.TemporaryDirectory() as tmp:
        with ex.Tee(Path(tmp)/'stdout.log'):
            assert sys.stdout is not out
        assert sys.stdout is out and sys.stderr is err


# ------------------------------------------------------------------ the memory watch
def test_memory_watch_folds_a_worker_report():
    from run_observation_chronological import MemoryWatch
    watch = MemoryWatch()
    watch.fold({'peak_process_rss_bytes': 10, 'peak_process_uss_bytes': 7,
                'minimum_system_available_bytes': 5, 'maximum_system_swap_growth_bytes': 3,
                'memory_margin_passed': True})
    report = watch.report()
    assert report['peak_process_rss_bytes'] == 10
    assert report['peak_process_uss_bytes'] == 7
    assert report['minimum_system_available_bytes'] == 5
    assert report['maximum_system_swap_growth_bytes'] == 3
    assert report['memory_margin_passed']


def test_a_worker_breach_stops_the_parent():
    from run_observation_chronological import MemoryWatch
    watch = MemoryWatch()
    watch.fold({'memory_margin_passed': False})
    assert not watch.report()['memory_margin_passed']
    with pytest.raises(MemoryError, match='margin breached'):
        watch.check()


def test_memory_watch_reports_uss_beside_rss():
    """The watch measures unique set size beside resident set size, and USS never exceeds
    RSS."""
    from run_observation_chronological import MemoryWatch
    watch = MemoryWatch()
    rss, uss, alive = watch._tree()
    assert alive >= 1
    assert rss > 0 and uss > 0
    assert uss <= rss, 'unique memory cannot exceed resident memory'


# ------------------------------------------------------------------ the calibration scope
def _scope_for(workers, tmp, procedure_identity='fixed'):
    import observation_protocol as op
    from set_alarm_k import calibration_scope
    cfg = op.configuration(tmp, Path(tmp)/'run', known_only=True,
                           procedure_identity=procedure_identity, workers=workers)
    return cfg, calibration_scope(cfg)


def test_the_backend_and_worker_count_are_in_the_calibration_scope():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'manifest.json').write_text('{}')
        one, scope_one = _scope_for(1, tmp)
        four, scope_four = _scope_for(4, tmp)
    assert one['execution_backend'] != four['execution_backend']
    assert scope_one['execution_backend'] == 'serial_production_annotation_core'
    assert scope_four['concurrent_clients'] == 4
    assert scope_one != scope_four, (
        'a run under a worker pool shares a calibration scope with a serial one')


def test_a_serial_record_is_refused_by_a_pooled_run():
    import observation_protocol as op
    from set_alarm_k import calibration_scope
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'manifest.json').write_text('{}')
        components = {'anchor': 'a', 'code': {'client.py': 'c'}, 'corpus': {'m': 'h'},
                      'design': {'num_classes': 8}, 'runtime': {'tf': '2'},
                      'test_population': {'labels': 'export'},
                      'procedure_version': oi.PROCEDURE_VERSION}
        identity = oi.components_digest(components)
        serial_cfg, _ = _scope_for(1, tmp, identity)
        pooled_cfg, _ = _scope_for(4, tmp, identity)
        record = {'base': identity, 'scope': json.dumps(calibration_scope(serial_cfg)),
                  'components': components,
                  'status': 'validated', 'recipe': 'conformal', 'alarm_tau': '-2.0', 'alpha': '0.5', 'rank': '1', 'k': '1', 'achieved': '0.5', 'stream_scores': '-2.0', 'seeds': '42',
                  'reserved': '45,46,47', 'partition': 'STRATIFIED', 'rounds': '51',
                  'clients': '10', 'code': 'c', 'runs': '1', 'condition': 'stratified10-26w-20pct',
                  'num_classes': '8', 'feedback': 'observational'}
        cc.validate_calibration(record, serial_cfg, components)
        with pytest.raises(ValueError, match='scope differs'):
            cc.validate_calibration(record, pooled_cfg, components)


def test_the_annotated_arm_takes_a_worker_count_and_refuses_one_outside_the_bound():
    """The annotated arm takes the same `--workers` the references take, defaulting to one,
    and refuses a count outside the executor's bound. The two backends are kept apart by the
    calibration scope, checked above; `tests/test_observation_pool.py` compares the
    artefacts they leave."""
    import inspect
    import run_observation_annotated as annotated
    assert inspect.signature(annotated.run).parameters['workers'].default == 1
    with pytest.raises(ValueError, match='between 1 and'):
        annotated.run(Path('/nonexistent'), Path('/nonexistent/out'), role='calibration',
                      workers=ex.MAX_WORKERS+1)
