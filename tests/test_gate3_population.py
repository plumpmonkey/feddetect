"""
The handling of stale region watches under procedure version 2, the gate-3 population
selector (`unrepresented` or `unconfirmed`), and the records a matched comparison between
two runs that differ only in that selector reads.

The client-round tests drive `client.FlowerClient._annotation_round` on the stub of
tests/test_lifecycle_client.py. The stale-watch ones run after the last monitored window:
the monitoring loop replaces a watch whose revision left service only on a window it
evaluates, so a version adopted after the last monitored window gets no new watch. They run
under procedure version 2's regional tests, whose builder and refresh read a block, and the
refresh one under version 1's baselines as well.

    python -m pytest tests/test_gate3_population.py
"""
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

from annotation import AnnotationLedger, ReferenceStats, SharedReference, save_shared_reference
import client as client_module
import lifecycle as lc
import observation_protocol as op
import regional_evidence as rev
import set_alarm_k
import test_lifecycle_client as tlc
from test_lifecycle_client import (ACFG, BUDGETED, CLASS2_FIT, CLASS2_VAL, CLASS4, D, SCFG, Stub,
                                   data, episode, label, make_store, read_state, record, run_round,
                                   watch, weights_for, write_state)

EVIDENCE = rev.EvidenceSettings().as_dict()
ACFG2 = dict(ACFG, evidence=EVIDENCE)                   # procedure version 2
SHARED2 = dict(tlc.SHARED, evidence=EVIDENCE)           # the shared arm under procedure 2
AFTER_MONITORING = dict(SCFG, monitoring_rounds=2)      # rounds 3 and 4 monitored; round 5 is not
PROCEDURES = pytest.mark.parametrize('acfg', [ACFG, ACFG2], ids=['procedure1', 'procedure2'])


def store_under(monkeypatch, acfg):
    """The harness builds its snapshots with its module-level settings; point them at the
    procedure under test."""
    monkeypatch.setattr(tlc, 'ST', lc.LifecycleSettings.from_config(acfg))


def run_with(state_dir, X, y, known, server_round, acfg, n_out=4, scfg=None, annotation_open=False):
    """`run_round` of the harness with the annotation settings given rather than its own."""
    stub = Stub(X, y, weights_for(n_out), known)
    cfg = {'annotation_cfg': json.dumps(acfg), 'annotation_stream': json.dumps(scfg or SCFG),
           'initial_classes': json.dumps([0, 1]), 'annotation_learning_classes': json.dumps([]),
           'annotation_open': 'True' if annotation_open else 'False',
           'annotation_state_dir': state_dir}
    return client_module.FlowerClient._annotation_round(stub, cfg, server_round, known)


# ------------------------------------------------------------- the stale watch, in the module
def test_a_version_change_removes_the_watch_of_a_revision_it_does_not_keep_without_an_episode():
    """The episode has closed, the block stays, and no later window replaces the watch: a
    version change removes the watch of a revision it does not keep. A watch of a retained
    revision keeps its block."""
    watches = {2: lc.RegionWatch(2, 2, 'c2:local:v1', blocked=True),
               4: lc.RegionWatch(4, 4, 'c4:local:v1', blocked=True, qualifying=1)}
    assert lc.retire_episodes({}, watches, ['c2:local:v2', 'c4:local:v1'], 60) == []
    assert set(watches) == {4}
    assert watches[4].blocked and watches[4].qualifying == 0     # the block stands, the counters reset


def test_a_version_change_closes_an_open_episode_as_replaced_and_removes_its_watch():
    ep = lc.Episode('e', 2, 2, 'c2:local:v1', lc.ALARM, 4, .5)
    watches = {2: lc.RegionWatch(2, 2, 'c2:local:v1', blocked=True, episode='e')}
    assert lc.retire_episodes({'e': ep}, watches, ['c2:local:v2'], 60) == ['e']
    assert ep.closure == lc.REPLACED and ep.closed_round == 60
    assert not watches


def test_dropping_retired_watches_names_the_regions_and_keeps_the_rest():
    watches = {2: lc.RegionWatch(2, 2, 'c2:local:v1', blocked=True),
               4: lc.RegionWatch(4, 4, 'c4:local:v2', blocked=True, clearing=2),
               1: lc.RegionWatch(1, 1, 'c1:historical:v0')}
    assert lc.drop_retired_watches(watches, ['c4:local:v2', 'c1:historical:v0']) == [2]
    assert set(watches) == {1, 4} and watches[4].clearing == 2    # a refresh resets nothing here
    assert lc.drop_retired_watches(watches, ['c4:local:v2', 'c1:historical:v0']) == []


def test_blocked_regions_reads_a_block_only_under_a_retained_revision():
    watches = {2: lc.RegionWatch(2, 2, 'c2:local:v1', blocked=True),
               4: lc.RegionWatch(4, 4, 'c4:local:v2', blocked=True),
               1: lc.RegionWatch(1, 1, 'c1:historical:v0', blocked=False)}
    assert lc.blocked_regions(watches, ['c4:local:v2', 'c1:historical:v0']) == [4]
    assert lc.blocked_regions(watches, ['c2:local:v1', 'c4:local:v2']) == [2, 4]
    assert lc.blocked_regions(watches, []) == []


# ------------------------------------------------------------- the stale watch, in the round
def audit_cal(ledger, idx, y, server_round):
    """Whole-window audit labels assigned to calibration use: eligible to support a region
    under any version, and under procedure 2 those of half B."""
    idx = np.asarray(idx)
    ledger.add(idx, y[idx], server_round, 'audit', ['cal'] * len(idx), version=2, purpose='audit')


def patch_state(state_dir, **fields):
    path = os.path.join(state_dir, 'client_0_state.json')
    with open(path) as fh:
        cstate = json.load(fh)
    cstate.update(fields)
    with open(path, 'w') as fh:
        json.dump(cstate, fh)


@PROCEDURES
def test_after_monitoring_a_block_under_a_retired_revision_no_longer_stops_the_refresh(tmp_path, monkeypatch, acfg):
    """Version 2 in service, its region's watch still naming the retired revision 1 and
    blocked, no episode, and no window left to replace the watch. The scheduled refresh
    does not read the stale block, and the region takes support; a block under a revision
    the version holds is still read."""
    store_under(monkeypatch, acfg)
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    assert v2.regional_tests == ('evidence' in acfg)
    assert 'c2:local:v1' in v2.revision_ids and 'c4:local:v2' in v2.revision_ids
    write_state(state_dir, store, v2,
                {0: record(0, lc.LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, lc.LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, lc.LOCAL, 'local', 'c2:local:v1'),
                 4: record(4, lc.LOCAL, 'local', 'c4:local:v2')},
                watches=[watch(2, 2, 'c2:local:v0', blocked=True),      # a revision v2 does not hold
                         watch(4, 4, 'c4:local:v2', blocked=True)])     # one it does
    patch_state(state_dir, next_refresh=1)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    audit_cal(ledger, CLASS2_FIT[:40], y, 4)      # route to region 2
    audit_cal(ledger, CLASS4[:40], y, 4)          # route to region 4
    ledger.save()

    _, _, metrics = run_with(state_dir, X, y, [0, 1, 2, 4], 5, acfg, n_out=5, scfg=AFTER_MONITORING)
    assert metrics.get('version_refresh') == 1, 'the refresh built nothing'
    assert metrics['post_prov_2'] == 1, 'the block of a retired revision stopped the refresh'
    assert metrics['post_prov_4'] == 0, 'the block of a revision the version holds was not read'
    # the stale watch is still in the state: it is the readers that ignore it, and a
    # version change removes it (the tests below)
    assert read_state(state_dir)['watches']['4']['blocked'] is True


def test_a_rollback_removes_the_rejected_revisions_watch_and_keeps_the_retained_block(tmp_path):
    """The rollback of tests/test_lifecycle_client.py, with both watches blocked: the
    rejected revision's watch goes with its revision, the retained one keeps its block."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, lc.LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, lc.LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, lc.SHARED_PROVISIONAL, 'shared', 'c2:local:v1')},
                episodes=[episode('ep-two', 2, 2, 'c2:local:v1'),
                          episode('ep-one', 1, 1, 'c1:historical:v0')],
                watches=[watch(2, 2, 'c2:local:v1', 'ep-two', blocked=True),
                         watch(1, 1, 'c1:historical:v0', 'ep-one', blocked=True)])
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('rollback') == 1 and cstate['active_version'] == 0
    assert cstate['episodes']['ep-two']['closure'] == lc.MISMATCH
    assert '2' not in cstate['watches'], 'the rejected revision left its watch behind'
    assert cstate['watches']['1']['blocked'] is True and cstate['watches']['1']['clearing'] == 0


def shared_then_local(tmp_path, monkeypatch):
    """Class 4 published by the federation and adopted here at round 5 under procedure 2;
    then this site's own fitting and validation evidence of class 4, at the mode the shared
    reference was built from, so the takeover at round 7 passes the incumbent's gate and
    rolls nothing back."""
    store_under(monkeypatch, ACFG2)
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(5))
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(), cov=cov.tolist(),
                                                     contributors={'7': 200}, versions={}, published_round=4))
    write_state(state_dir, store, v1,
                {0: record(0, lc.LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, lc.LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, lc.LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}})
    run_with(state_dir, X, y, [0, 1, 2, 4], 5, SHARED2, n_out=5)
    after5 = read_state(state_dir)
    assert after5['classes']['4']['state'] == lc.SHARED_PROVISIONAL
    shared_revision = after5['classes']['4']['revision_id']
    assert shared_revision.startswith('c4:shared@r4:')
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS4[:60], y, 6, 'fit')
    label(ledger, CLASS4[60:90], y, 6, 'val')
    return X, y, state_dir, shared_revision, ledger


def test_a_takeover_builds_its_support_without_reading_the_replaced_revisions_block(tmp_path, monkeypatch):
    """The build site. A version is built before the watches of the revisions it replaces
    are retired, so the block of the shared revision a local takeover replaces is still in
    the state when the new version takes its acquired support, and the takeover rolls
    nothing back first. The build must not read it."""
    X, y, state_dir, shared_revision, ledger = shared_then_local(tmp_path, monkeypatch)
    audit_cal(ledger, CLASS4[100:140], y, 6)        # route to region 4
    ledger.save()
    patch_state(state_dir, watches={'4': watch(4, 4, shared_revision, blocked=True)})

    _, _, metrics = run_with(state_dir, X, y, [0, 1, 2, 4], 7, SHARED2, n_out=5)
    assert metrics.get('version_switch_c4') == 1, 'the local takeover never happened'
    assert not metrics.get('rollback'), 'the takeover rolled the shared reference back first'
    assert metrics['post_prov_4'] == 1, 'the replaced revision\'s block was read when the version was built'
    watches = read_state(state_dir)['watches']
    assert '4' not in watches or watches['4']['revision_id'] != shared_revision


# ------------------------------------------------------------- the gate-3 population selector
def test_the_selector_defaults_to_unconfirmed_and_refuses_anything_else():
    assert lc.LifecycleSettings.from_config({}).gate3_population == 'unconfirmed'
    assert lc.LifecycleSettings.from_config({'gate3_population': 'unrepresented'}).gate3_population == 'unrepresented'
    assert lc.LifecycleSettings.from_config({'gate3_population': 'unconfirmed'}).gate3_population == 'unconfirmed'
    with pytest.raises(ValueError, match='gate3_population'):
        lc.LifecycleSettings.from_config({'gate3_population': 'confirmed_excluded'})
    assert lc.GATE3_POPULATIONS == ('unrepresented', 'unconfirmed')
    assert op.GATE3_POPULATIONS is lc.GATE3_POPULATIONS


class FakeReference:
    """A scorer with one score for every row, so what a gate reads is set by the test."""

    def __init__(self, score, classes, threshold=0.5):
        self._score, self.classes, self.threshold = float(score), list(classes), float(threshold)
        self.means, self.precision, self.class_precision = {}, None, {}

    def score(self, X):
        return np.full(len(X), self._score)


def _population_case(tmp_path):
    """Class 0 historical, class 2 labelled with validation and calibration evidence, class 4
    labelled for fitting only. The version in service flags everything; the candidate,
    which adds class 2, flags nothing, so whatever gate 3 counts as unresolved it fails on."""
    X, y = np.zeros((1400, 1), np.float32), np.zeros(1400, dtype=np.int64)
    y[1000:1200], y[1200:] = 2, 4
    ledger = AnnotationLedger(str(tmp_path / 'ledger.json'))
    ledger.add(np.arange(1000, 1150), y[1000:1150], 2, lc.RESERVE_ROLE, ['val'] * 150, purpose='reserve')
    ledger.add(np.arange(1150, 1200), y[1150:1200], 2, 'audit', ['cal'] * 50, purpose='audit')
    ledger.add(np.arange(1200, 1400), y[1200:], 2, 'learning', ['fit'] * 200, purpose='learning')
    version = type('V', (), {})()
    version.ref, version.known = FakeReference(1., [0]), [0]
    candidate = FakeReference(0., [0, 2])

    def evaluate(known, population):
        st = lc.LifecycleSettings.from_config(dict(ACFG, gate3_population=population))
        return lc.gate_reference(candidate, version, [2], X, y, np.arange(1000), known, ledger, st)
    return evaluate


def _without_gate3(report):
    d = dataclasses.asdict(report)
    for key in ('candidate', 'retained', 'unresolved_n', 'gate3', 'gate3_untested', 'outcome3'):
        d.pop(key)
    return json.dumps(d, sort_keys=True, default=str)     # NaN serialises as NaN, so it compares


def test_the_selector_changes_gate_three_alone_on_an_identical_candidate(tmp_path):
    evaluate = _population_case(tmp_path)
    # class 4 confirmed by the federation, no reference here, 200 of its labels flagged by
    # the version in service: `unrepresented` counts them as unresolved and the
    # candidate, which flags none, fails gate 3
    spec = evaluate([0, 2, 4], 'unrepresented')
    assert spec.outcome3.outcome == lc.FAIL and spec.unresolved_n == 200 and spec.retained == 0.
    assert not spec.accepted and spec.blocked_by(2) == 'gate 3'
    # `unconfirmed` leaves the confirmed class out: nothing is unresolved, gate 3 has no evidence,
    # and the candidate is adopted on gates 1 and 2
    armb = evaluate([0, 2, 4], 'unconfirmed')
    assert armb.outcome3.outcome == lc.NOT_EVALUABLE and armb.unresolved_n == 0 and armb.gate3_untested
    assert armb.accepted
    # every other reading of the candidate is the same under the two rules
    assert _without_gate3(spec) == _without_gate3(armb)
    assert spec.outcome1.outcome == lc.PASS and spec.outcome2[2].outcome == lc.PASS


def test_a_labelled_class_the_federation_has_not_confirmed_stays_in_the_population(tmp_path):
    evaluate = _population_case(tmp_path)
    for population in lc.GATE3_POPULATIONS:
        report = evaluate([0, 2], population)      # class 4 labelled, not confirmed
        assert report.outcome3.outcome == lc.FAIL and report.unresolved_n == 200, population
        assert report.blocked_by(2) == 'gate 3'


# ------------------------------------------------------------- the two populations on real references
OVERLAP = np.arange(1600, 1700)      # rows that look like class 2's fitting mode, labelled 4


def overlap_data():
    """A confirmed family, class 4, whose labelled events
    sit where the arriving class 2 is fitted, so a reference for class 2 covers them."""
    X, y = data()
    rng = np.random.default_rng(11)
    X = np.concatenate([X, rng.normal(16.0, 0.4, size=(len(OVERLAP), D)).astype(np.float32)])
    y = np.concatenate([y, np.full(len(OVERLAP), 4, dtype=np.int64)])
    return X, y


def informed(cls):
    return {'cls': cls, 'state': 'informed', 'source': '', 'revision_id': '',
            'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
            'reason': '', 'failures': []}


def candidate_round(root, population, known, next_refresh=99, before_round=None):
    """One round in which the client holds a local candidate for class 2 and labelled
    events of class 4 that the version in service flags and the candidate would not.
    `next_refresh` of 1 makes the scheduled support refresh due in the round, before any
    candidate is gated; `before_round` runs once the state is built and before the round,
    so a patch applies to the round alone."""
    X, y = overlap_data()
    state_dir, store, _ = make_store(root, X, y, weights_for(5))
    v0 = store.load(0)
    write_state(state_dir, store, v0,
                {0: record(0, lc.LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, lc.LOCAL, 'historical', 'c1:historical:v0'),
                 **{c: informed(c) for c in known if c not in (0, 1)}})
    patch_state(state_dir, next_refresh=next_refresh)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:60], y, 4, 'fit', purpose='learning', role='learning')
    label(ledger, CLASS2_FIT[60:80], y, 4, 'val', purpose='learning', role='learning')
    label(ledger, OVERLAP, y, 4, 'fit', purpose='learning', role='learning')
    ledger.save()
    if before_round is not None:
        before_round()
    _, _, metrics = run_round(state_dir, X, y, known, 5, n_out=5, acfg=dict(ACFG, gate3_population=population))
    files = {name: (Path(state_dir) / name).read_text()
             for name in ('client_0_ledger.json', 'client_0_state.json')}
    return metrics, files


def _comparable(metrics):
    return {k: v for k, v in metrics.items() if not any(t in k for t in ('second', 'time', 'elapsed'))}


def test_when_the_labelled_class_is_unconfirmed_both_populations_refuse_and_nothing_else_moves(tmp_path):
    """The same candidate with class 4 unconfirmed: the population is the same under both
    rules, so the round is byte-identical through the gate evaluation, which is as far as
    a run can show that the selector consumes nothing."""
    a, a_files = candidate_round(tmp_path / 'a', 'unrepresented', [0, 1, 2])
    b, b_files = candidate_round(tmp_path / 'b', 'unconfirmed', [0, 1, 2])
    assert a.get('version_candidate') == 1 and a.get('version_pending') == 1
    assert json.loads(a['fingerprint'])['candidates'][0]['gate3'] == lc.FAIL
    assert _comparable(a) == _comparable(b)
    assert a_files == b_files


# ------------------------------------------------------------- declared per run, outside the scope
def test_the_selector_is_declared_at_start_recorded_in_the_configuration_and_outside_the_scope(tmp_path, monkeypatch):
    assert 'annotation.gate3_population' in set_alarm_k.SCOPE_EXCLUDED
    cfgs = {p: op.configuration(Path('/nonexistent'), tmp_path, procedure_identity='fixed',
                                acquisition='session', role='arrival', gate3_population=p)
            for p in lc.GATE3_POPULATIONS}
    assert {p: c['annotation']['gate3_population'] for p, c in cfgs.items()} == {
        'unrepresented': 'unrepresented', 'unconfirmed': 'unconfirmed'}
    tokens = {set_alarm_k.scope_token(set_alarm_k.calibration_scope(c)) for c in cfgs.values()}
    assert len(tokens) == 1, 'the two populations differ in scope, so a record would not serve both'
    # the default is `unconfirmed`; `unrepresented` has to be declared
    default = op.configuration(Path('/nonexistent'), tmp_path, procedure_identity='fixed', role='arrival')
    assert default['annotation']['gate3_population'] == 'unconfirmed'
    with pytest.raises(ValueError, match='gate3_population'):
        op.configuration(Path('/nonexistent'), tmp_path, procedure_identity='fixed', role='arrival',
                         gate3_population='confirmed_excluded')
    # a configuration file that carries the key is refused rather than read
    real = op.yaml.safe_load

    def smuggled(text):
        loaded = real(text)
        loaded['annotation']['gate3_population'] = 'unconfirmed'
        return loaded
    monkeypatch.setattr(op.yaml, 'safe_load', smuggled)
    with pytest.raises(ValueError, match='declared at launch'):
        op.configuration(Path('/nonexistent'), tmp_path, procedure_identity='fixed', role='arrival')


def test_initial_history_coverage_is_read_off_the_corpus(tmp_path):
    """The premise behind the scope exclusion for a known-only consumer, per client: which
    initial classes its fitting history lacks."""
    (tmp_path / 'manifest.json').write_text(json.dumps({'initial_classes': [0, 1, 7]}))
    np.save(tmp_path / 'y0.npy', np.array([0, 0, 1, 1, 7, 7, 2]))
    np.savez(tmp_path / 'roles0.npz', fit=np.array([0, 1, 2, 3]), cal=np.array([4]), val=np.array([5]))
    np.save(tmp_path / 'y1.npy', np.array([0, 7, 1, 1, 7, 7, 2]))
    np.savez(tmp_path / 'roles1.npz', fit=np.array([0, 1, 2]), cal=np.array([4]), val=np.array([5]))
    assert op.initial_history_coverage(tmp_path, [0, 1]) == {0: [7], 1: []}


# ------------------------------------------------------------- nothing else moves


def test_the_round_config_digest_ignores_the_population_and_the_run_directory_only():
    base = {'annotation_cfg': json.dumps(dict(ACFG, gate3_population='unrepresented')),
            'annotation_state_dir': '/runs/a/annotation', 'annotation_open': 'True',
            'annotation_alarm_regions': '[2]', 'annotation_alarm_regions_round': 4}
    other = dict(base, annotation_cfg=json.dumps(dict(ACFG, gate3_population='unconfirmed')),
                 annotation_state_dir='/runs/b/annotation')
    assert lc.round_config_digest(base) == lc.round_config_digest(other)
    assert lc.round_config_digest(base) != lc.round_config_digest(dict(base, annotation_alarm_regions='[]'))
    assert lc.round_config_digest(base) != lc.round_config_digest(
        dict(base, annotation_cfg=json.dumps(dict(ACFG, min_local_val=99))))


def test_the_ledger_digest_reads_the_order_labels_were_revealed_in(tmp_path):
    X, y = data()
    one = AnnotationLedger(str(tmp_path / 'one.json'))
    two = AnnotationLedger(str(tmp_path / 'two.json'))
    label(one, CLASS2_FIT[:5], y, 3, 'fit'); label(one, CLASS4[:5], y, 4, 'fit')
    label(two, CLASS4[:5], y, 4, 'fit'); label(two, CLASS2_FIT[:5], y, 3, 'fit')
    assert set(one.entries) == set(two.entries)
    assert lc.ledger_digest(one) != lc.ledger_digest(two)


# ------------------------------------------------------------- the fingerprints and the reader
def test_the_reference_digest_reads_the_parameters_that_score():
    X, y = data()
    idx = np.arange(0, 800)

    def reference(fpr=0.02, extra=None):
        ref = ReferenceStats(0.05).fit(X[idx], y[idx], [0, 1])
        if extra is not None:
            ref.add_class(X[extra], y[extra], 2, 0.5)
        ref.calibrate(X[idx[::3]], fpr)
        return ref
    assert lc.reference_digest(reference()) == lc.reference_digest(reference())
    assert lc.reference_digest(reference()) != lc.reference_digest(reference(fpr=0.05))       # the threshold
    assert lc.reference_digest(reference()) != lc.reference_digest(reference(extra=CLASS2_FIT))  # a class


def test_the_artefacts_digest_covers_this_clients_files_and_the_shared_references_only(tmp_path):
    state = tmp_path / 'annotation'
    (state / 'client_0_versions').mkdir(parents=True)
    (state / 'client_1_versions').mkdir()
    (state / 'client_0_state.json').write_text('{}')
    (state / 'client_0_versions' / 'v0.pkl').write_bytes(b'v0')
    (state / 'client_0_versions' / 'v0_baselines.json').write_text('{"2": {}}')
    (state / 'shared_reference_4.json').write_text('{"cls": 4}')
    (state / 'client_1_state.json').write_text('{}')
    (state / 'client_1_versions' / 'v0.pkl').write_bytes(b'v0')
    before = lc.client_artefacts_digest(str(state), 0)
    (state / 'client_1_state.json').write_text('{"other": 1}')       # another client's file
    (state / 'client_1_versions' / 'v0.pkl').write_bytes(b'changed')
    (state / 'client_0_state.json').write_text('{"own": 1}')         # this client's state: state_digest reads it
    assert lc.client_artefacts_digest(str(state), 0) == before
    (state / 'client_0_versions' / 'v0_baselines.json').write_text('{"2": {"provisional": true}}')
    assert lc.client_artefacts_digest(str(state), 0) != before          # a baseline moved
    after = lc.client_artefacts_digest(str(state), 0)
    (state / 'shared_reference_4.json').write_text('{"cls": 4, "n": 1}')
    assert lc.client_artefacts_digest(str(state), 0) != after           # a publication moved


# the reader, on synthetic records: two clients, five rounds, the final round declared,
# the first two rounds before any detector exists, as the runner's initial rounds are
INCOMING = {'config': 'c', 'weights': 'w', 'known': [0, 1], 'class_of_neuron': {'1': 0, '2': 1},
            'artefacts': 'a-in', 'state': 'st-in', 'roles': 'r'}


V0, V1 = 'v0-0000000000', 'v1-0000000000'     # content ids in the runner's form, `v<number>-<10 hex>`


def _fp(state, candidates=(), incoming=None, ledger='l', n=3, version_id=None, version=0):
    """A fingerprint whose detector in service is `v0` unless a decision was accepted, in
    which case the round leaves a new one, `v1`, as the runner would."""
    candidates = list(candidates)
    if version_id is None and version is not None:
        version_id = V1 if any(c.get('accepted') is True for c in candidates) else V0
    if version_id is not None and version == 0 and version_id == V1:
        version = 1
    return {'incoming': dict(incoming or INCOMING),
            'outgoing': {'artefacts': 'a-' + state, 'state': state, 'ledger': ledger, 'ledger_n': n,
                         'version': version, 'version_id': version_id},
            'candidates': candidates}


def full(overrides=None, rounds=5, clients=(0, 1)):
    """A complete inventory, every client identical on every round, no detector in the
    first two rounds, with the fingerprints given in `overrides` ({round: {client:
    fingerprint}}) in place of the defaults."""
    out = {rd: {c: (_fp(f's{rd}', version=None, version_id=None) if rd <= 2 else _fp(f's{rd}'))
                for c in clients} for rd in range(1, rounds + 1)}
    for rd, by_client in (overrides or {}).items():
        out[rd].update(by_client)
    return out


def test_the_state_digest_leaves_gate_threes_reading_out_and_nothing_else():
    """A candidate both arms accepted carries two gate-3 readings in the probe record; the
    digest reads the decision, not the reading."""
    base = {'active_version': 2, 'classes': {'2': {'state': 'local'}},
            'routing_probe': [{'round': 5, 'kind': 'candidate accepted', 'decision': {
                'source': 'local', 'accepted': True, 'classes': [2], 'gate1': lc.PASS,
                'gate3': lc.PASS, 'gate2': {'2': lc.PASS}}}]}
    other = json.loads(json.dumps(base))
    other['routing_probe'][0]['decision']['gate3'] = lc.NOT_EVALUABLE
    assert lc.state_digest(base) == lc.state_digest(other)
    refused = json.loads(json.dumps(base))
    refused['routing_probe'][0]['decision']['accepted'] = False
    assert lc.state_digest(base) != lc.state_digest(refused)
    moved = json.loads(json.dumps(base))
    moved['active_version'] = 3
    assert lc.state_digest(base) != lc.state_digest(moved)
    assert base['routing_probe'][0]['decision']['gate3'] == lc.PASS      # the record itself is untouched
    # a gate-3 failure recorded on a class: the failure stays, its figure and count, which
    # the population sets, do not; a gate-2 failure's figure stays
    failed = json.loads(json.dumps(base))
    failed['classes']['2']['failures'] = [{'gate': 3, 'figure': 0.0, 'n': 100, 'round': 5, 'reason': 'gate 3'}]
    other = json.loads(json.dumps(failed))
    other['classes']['2']['failures'][0].update(figure=0.5, n=50)
    assert lc.state_digest(failed) == lc.state_digest(other)
    assert lc.state_digest(failed) != lc.state_digest(base)
    gate2 = json.loads(json.dumps(failed))
    gate2['classes']['2']['failures'][0].update(gate=2)
    gate2_other = json.loads(json.dumps(gate2))
    gate2_other['classes']['2']['failures'][0].update(figure=0.5)
    assert lc.state_digest(gate2) != lc.state_digest(gate2_other)


