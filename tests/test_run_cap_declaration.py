"""The declared run cap: an optional design field, 14,500 when a condition declares none.

The 26-window conditions declare 18,850. A declaration without the field configures with
the default cap, which the first half of this file checks.
"""
import json
from pathlib import Path

import pytest

import acquisition_sessions
import observation_design as od
import observation_protocol as op
import set_alarm_k as sk
from observation_design import DesignError

pytestmark = pytest.mark.usefixtures('fixture_configuration')

ROOT = Path(__file__).resolve().parent.parent


def _corpus(tmp_path, design):
    """A directory whose manifest is what the builder writes for `design`."""
    d = od.validate(design)
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(d['clients'])]}
    od.check_manifest_agrees(manifest)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    return tmp_path


def _cfg(data, policy, known_only=False):
    return op.configuration(data, data/'unused', known_only=known_only, procedure_identity='fixed',
                            acquisition=policy, role='arrival' if not known_only else 'calibration')


def test_the_default_is_the_production_cap():
    assert acquisition_sessions.RUN_CAP == 14500
    assert op.PRODUCTION_DESIGN['run_cap'] == 14500
    assert 'run_cap' not in od.REPRODUCTION


def test_a_declaration_without_a_cap_writes_the_manifest_it_always_did(tmp_path):
    flat = od.flat_fields(od.validate(od.REPRODUCTION))
    assert 'run_cap' not in flat
    data = _corpus(tmp_path, od.REPRODUCTION)
    assert op.declared_design(data)['run_cap'] == 14500
    for policy in ('session', 'periodic'):
        assert _cfg(data, policy)['annotation']['total_budget'] == 14500


def test_a_corpus_with_no_manifest_falls_back_to_the_production_cap(tmp_path):
    assert op.declared_design(tmp_path)['run_cap'] == 14500


def test_a_declaration_without_a_cap_runs_at_14500(tmp_path):
    design = {k: v for k, v in json.loads(json.dumps(od.REPRODUCTION)).items() if k != 'run_cap'}
    assert _cfg(_corpus(tmp_path, design), 'session')['annotation']['total_budget'] == 14500


def test_the_declared_cap_reaches_both_arms_and_the_manifest(tmp_path):
    design = {**od.REPRODUCTION, 'run_cap': 18850}
    d = od.validate(design)
    assert od.flat_fields(d)['run_cap'] == 18850
    data = _corpus(tmp_path, design)
    session, periodic = _cfg(data, 'session'), _cfg(data, 'periodic')
    assert session['annotation']['total_budget'] == periodic['annotation']['total_budget'] == 18850


def test_the_drain_policy_is_untouched_by_the_cap(tmp_path):
    base = _cfg(_corpus(tmp_path/'a', od.REPRODUCTION), 'drain')
    capped = _cfg(_corpus(tmp_path/'b', {**od.REPRODUCTION, 'run_cap': 18850}), 'drain')
    assert base['annotation']['total_budget'] == capped['annotation']['total_budget'] == 20*18000


def test_a_record_at_one_cap_is_refused_by_a_run_at_the_other(tmp_path):
    """The cap is in the calibration scope, so each cap needs its own calibration."""
    old = sk.calibration_scope(_cfg(_corpus(tmp_path/'a', od.REPRODUCTION), 'session'))
    new = sk.calibration_scope(_cfg(_corpus(tmp_path/'b', {**od.REPRODUCTION, 'run_cap': 18850}),
                                    'session'))
    diff = sk.scope_diff(old, new)
    assert diff and any('total_budget' in str(k) for k in diff)
    assert sk.scope_token(old) != sk.scope_token(new)


def test_a_manifest_that_drops_a_declared_cap_is_refused(tmp_path):
    d = od.validate({**od.REPRODUCTION, 'run_cap': 18850})
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(10)]}
    manifest.pop('run_cap')
    with pytest.raises(DesignError, match='run_cap'):
        od.check_manifest_agrees(manifest)


@pytest.mark.parametrize('bad', [0, -1, 18850.0, True, '18850'])
def test_a_malformed_cap_is_refused(bad):
    with pytest.raises(DesignError, match='run_cap'):
        od.validate({**od.REPRODUCTION, 'run_cap': bad})


@pytest.mark.parametrize('name', ['stratified10-five-abundant-first', 'stratified10-five-rare-first',
                                  'stratified10-five-spoofing-half', 'stratified10-five-spoofing-double',
                                  'oneclass7-shared-background-five', 'halfbenign10-skew-five-30pct',
                                  'fine34-five-families'])
def test_every_five_arrival_condition_declares_18850(name):
    d = od.load(ROOT/'conditions'/f'{name}.json')
    assert d['run_cap'] == 18850 == 14500*d['observation_intervals']//20


def test_an_undeclared_cap_in_the_manifest_is_refused_and_never_used(tmp_path):
    """A declaration without `run_cap` and a manifest whose flat field says 18,850 fail the
    agreement check, and the configuration reads the cap from the declaration, so even a
    caller that skips the check gets 14,500."""
    d = od.validate(od.REPRODUCTION)
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(10)],
                'run_cap': 18850}
    with pytest.raises(DesignError, match='run_cap'):
        od.check_manifest_agrees(manifest)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    assert op.declared_design(tmp_path)['run_cap'] == 14500
    for policy in ('session', 'periodic'):
        assert _cfg(tmp_path, policy)['annotation']['total_budget'] == 14500


def test_a_declared_cap_the_manifest_contradicts_is_refused():
    d = od.validate({**od.REPRODUCTION, 'run_cap': 18850})
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(10)], 'run_cap': 14500}
    with pytest.raises(DesignError, match='run_cap'):
        od.check_manifest_agrees(manifest)


def test_the_entry_sequence_refuses_a_corpus_with_an_undeclared_cap(tmp_path):
    """The refusal reaches a run: `verify_design`, which the entry sequence runs, refuses a
    real fixture corpus whose manifest gains an undeclared cap, and accepts it untouched."""
    import observation_fixture as of
    import observation_identity as oi
    fx = of.build_fixture(tmp_path, seed=42)
    with of.fixture_source(fx.export):
        oi.verify_design(fx.data, fx.manifest)
        with pytest.raises(oi.IdentityError, match='run_cap'):
            oi.verify_design(fx.data, {**fx.manifest, 'run_cap': 18850})
