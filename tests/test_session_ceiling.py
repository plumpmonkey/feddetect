"""The declared session ceiling: an optional field, 800 when undeclared, that reaches both
acquisition arms and bounds every client's labels in every round."""
import json
from pathlib import Path

import numpy as np
import pytest

import acquisition_sessions
import observation_design as od
import observation_protocol as op
import set_alarm_k as sk
from observation_design import DesignError

pytestmark = pytest.mark.usefixtures('fixture_configuration')

ROOT = Path(__file__).resolve().parent.parent


def _corpus(tmp_path, design):
    d = od.validate(design)
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(d['clients'])]}
    od.check_manifest_agrees(manifest)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    return tmp_path


def _ceiling(data, policy='session'):
    cfg = op.configuration(data, data/'unused', procedure_identity='fixed', acquisition=policy, role='arrival')
    return cfg['annotation']['sessions']['ceiling'], cfg


def test_undeclared_is_800_and_no_schema_2_condition_declares_a_ceiling(tmp_path):
    assert acquisition_sessions.CEILING == 800
    assert _ceiling(_corpus(tmp_path, od.REPRODUCTION))[0] == 800
    for p in (ROOT/'conditions').glob('*.json'):
        d = json.loads(p.read_text())
        if d['schema'] == 2:
            assert 'session_ceiling' not in d, p.stem


@pytest.mark.parametrize('c', [400, 200])
def test_the_declared_ceiling_reaches_both_arms(tmp_path, c):
    base = od.load(ROOT/'conditions'/'stratified10-five-abundant-first.json')
    d = od.validate({**base, 'name': f'stratified10-five-ceiling-{c}', 'session_ceiling': c})
    data = _corpus(tmp_path, d)
    for policy in ('session', 'periodic'):
        ceiling, cfg = _ceiling(data, policy)
        assert ceiling == c and cfg['annotation']['total_budget'] == 18850


def test_a_record_at_one_ceiling_is_refused_at_another(tmp_path):
    a = sk.calibration_scope(_ceiling(_corpus(tmp_path/'a', od.REPRODUCTION))[1])
    b = sk.calibration_scope(_ceiling(_corpus(tmp_path/'b', {**od.REPRODUCTION, 'session_ceiling': 400}))[1])
    assert any('ceiling' in str(k) for k in sk.scope_diff(a, b))


@pytest.mark.parametrize('bad', [99, 0, 400.0, True])
def test_a_ceiling_below_the_ordinary_budget_or_malformed_is_refused(bad):
    with pytest.raises(DesignError, match='session_ceiling'):
        od.validate({**od.REPRODUCTION, 'session_ceiling': bad})


def test_an_undeclared_ceiling_in_the_manifest_is_refused_and_never_used(tmp_path):
    d = od.validate(od.REPRODUCTION)
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(10)], 'session_ceiling': 200}
    with pytest.raises(DesignError, match='session_ceiling'):
        od.check_manifest_agrees(manifest)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    assert _ceiling(tmp_path)[0] == 800


def test_only_an_observational_record_may_differ_in_ceiling():
    from calibration_compat import CEILING_KEY, ceiling_permitted
    assert ceiling_permitted({'feedback': 'observational'}, CEILING_KEY, 800, 200)
    assert not ceiling_permitted({'feedback': 'intervening'}, CEILING_KEY, 800, 200)
    assert not ceiling_permitted({}, CEILING_KEY, 800, 200)
    assert not ceiling_permitted({'feedback': 'observational'}, 'annotation.total_budget', 18850, 9425)


SCRIPT = r"""
import json, sys
from pathlib import Path
import numpy as np
import observation_fixture as of, run_observation_annotated as annotated, set_alarm_k as sk
from annotation import AnnotationLedger
tmp = Path(sys.argv[1])
base = json.loads(json.dumps(of.FIXTURE_DESIGN))
cal = of.build_fixture(tmp, seed=42, design=base, name='data42')
low = {**base, 'name': 'fixture-ceiling-250', 'session_ceiling': 250}
arr = of.build_fixture(tmp, seed=43, design=low, export=cal.export, name='data43')
with of.fixture_source(cal.export):
    annotated.run(cal.data, tmp/'calibration', seed=42, role='calibration',
                  reserved_seeds='45,46,47', acquisition='session')
    st = json.loads((tmp/'calibration'/'started.json').read_text())
    rec = tmp/'alarm.txt'
    sys.argv = ['set_alarm_k.py', str(tmp/'calibration'), '--write', '--output', str(rec),
                '--base', st['base'], '--code', st['code_identity'], '--seeds', '42',
                '--reserved-seeds', '45,46,47', '--alpha', '0.5']
    sk.main()
    annotated.run(arr.data, tmp/'arrival', calibration=rec, seed=43, role='arrival', acquisition='session')
peak = 0; labelled = 0
for led in (tmp/'arrival'/'annotation').glob('client_*_ledger.json'):
    r = AnnotationLedger(str(led)).rounds()
    labelled += len(r)
    if len(r): peak = max(peak, int(np.bincount(r).max()))
print(json.dumps({'labelled': labelled, 'peak': peak}))
"""


def test_one_calibration_serves_a_lower_ceiling_and_the_ceiling_binds(tmp_path):
    """End to end through the runner, in its own process: a producer at the default 800,
    its record, and an arrival run at a ceiling of 250 that reads it. The arrival must be
    admitted and no client may label more than 250 in any round."""
    import subprocess
    import sys
    done = subprocess.run([sys.executable, '-c', SCRIPT, str(tmp_path)], cwd=ROOT,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out['labelled'] > 0, 'nothing was labelled, so the ceiling was never tested'
    assert out['peak'] <= 250, out
    started = json.loads((tmp_path/'arrival'/'started.json').read_text())
    assert started.get('permitted_scope') or 'ceiling' in json.dumps(started), \
        'the run did not record that it read a record under another ceiling'
