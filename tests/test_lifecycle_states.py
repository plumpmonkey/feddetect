"""
The operational state per confirmed class, the three gate outcomes, adoption and local
takeover, and the rollback rebuild: the fallback in service, the calibration labels a rebuilt candidate
excludes, the classes it leaves behind, and the regions it leaves unsupported.

    python -m pytest tests/test_lifecycle_states.py
"""
import json

import numpy as np
import pytest

from annotation import (DetectorVersion, ReferenceRevision, ReferenceStats, SnapshotStore)
from lifecycle import (FAIL, GateOutcome, INFORMED, LOCAL, LifecycleSettings, NOT_EVALUABLE,
                       PASS, PENDING, SHARED_PROVISIONAL, SHARED_VALIDATED, UNAWARE,
                       ClassRecord, adopt, adoption_allowed, carry_revisions, confirm,
                       initial_revisions, load_class_records, rebuild_after_rollback,
                       revision_in_service, save_class_records, sync_records, validate)

ST = LifecycleSettings.from_config({})


def gate(n, outcome, figure=0.1, number=2):
    return GateOutcome(number, outcome, figure, n)


def reference(seed=0, classes=(0, 1), n=90):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(4.0 * c, 1.0, size=(n, 46)) for c in classes])
    y = np.concatenate([np.full(n, c) for c in classes]).astype(np.int64)
    ref = ReferenceStats(0.05).fit(X, y, list(classes))
    ref.calibrate(X, 0.01)
    return ref, X, y


def version(number, classes=(0, 1), revisions=None, seed=0, created_round=1):
    ref, _, _ = reference(seed, classes)
    rng = np.random.default_rng(seed + 5)
    weights = [rng.normal(size=(46, 50)).astype(np.float32), np.zeros(50, np.float32),
               rng.normal(size=(50, 25)).astype(np.float32), np.zeros(25, np.float32),
               rng.normal(size=(25, len(classes) + 1)).astype(np.float32),
               np.zeros(len(classes) + 1, np.float32)]
    null = {c: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002, 'mu_mmd': 0.1, 'sd_mmd': 0.01}
            for c in classes}
    null[-1] = {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
                'mu_mmd': float('nan'), 'sd_mmd': float('nan')}
    return DetectorVersion(number, ref, weights, 1.0, null, created_round, list(classes),
                           {i + 1: c for i, c in enumerate(classes)},
                           revisions=revisions or initial_revisions(classes))


# ----------------------------------------------------------------------------- confirmation
def test_confirmation_makes_an_unmet_class_informed_and_never_resets_another():
    records = confirm({}, [0, 2], 5)
    assert records[2].state == INFORMED and records[2].confirmed_round == 5
    records[2].state = LOCAL
    confirm(records, [0, 2], 9)
    assert records[2].state == LOCAL and records[2].confirmed_round == 5


def test_a_class_that_failed_a_gate_never_returns_to_informed():
    records = confirm({}, [2], 5)
    records[2].record_failure(gate(12, FAIL, 0.6), 7, 'gate 2 failed')
    assert records[2].state == PENDING
    confirm(records, [2], 9)
    assert records[2].state == PENDING and records[2].reason == 'gate 2 failed'


def test_the_pending_record_keeps_every_failure_across_retries():
    record = ClassRecord(cls=2, state=INFORMED)
    record.record_failure(gate(12, FAIL, 0.61), 7, 'first')
    record.record_failure(gate(18, FAIL, 0.44), 11, 'second')
    assert record.state == PENDING and len(record.failures) == 2
    assert [f['round'] for f in record.failures] == [7, 11]
    assert [round(f['figure'], 2) for f in record.failures] == [0.61, 0.44]
    assert record.reason == 'second'


# ----------------------------------------------------------------------------- adoption
def test_a_shared_reference_with_no_local_validation_is_adopted_provisionally():
    record = ClassRecord(cls=2, state=INFORMED)
    adopt(record, 'shared', 'c2:shared@r6:v1', gate(4, NOT_EVALUABLE), 8)
    assert record.state == SHARED_PROVISIONAL and record.validated_round is None
    assert record.adopted_round == 8 and record.source == 'shared'


def test_a_shared_reference_that_passes_gate_two_at_adoption_is_validated_at_once():
    record = ClassRecord(cls=2, state=INFORMED)
    adopt(record, 'shared', 'c2:shared@r6:v1', gate(12, PASS, 0.05), 8)
    assert record.state == SHARED_VALIDATED and record.validated_round == 8


def test_local_supersedes_either_shared_state():
    for state in (SHARED_PROVISIONAL, SHARED_VALIDATED):
        record = ClassRecord(cls=2, state=state, source='shared', revision_id='c2:shared@r6:v1')
        adopt(record, 'local', 'c2:local:v3', gate(12, PASS, 0.03), 12)
        assert record.state == LOCAL and record.revision_id == 'c2:local:v3'
        assert record.source == 'local'


def test_validation_continues_after_a_provisional_adoption():
    record = ClassRecord(cls=2, state=SHARED_PROVISIONAL, source='shared', adopted_round=8)
    validate(record, gate(6, NOT_EVALUABLE), 10)
    assert record.state == SHARED_PROVISIONAL           # not enough labels yet: nothing changes
    validate(record, gate(12, PASS, 0.04), 12)
    assert record.state == SHARED_VALIDATED and record.validated_round == 12


def test_a_shared_reference_failing_gate_two_at_a_later_check_goes_pending():
    record = ClassRecord(cls=2, state=SHARED_VALIDATED, source='shared', adopted_round=8)
    validate(record, gate(14, FAIL, 0.55), 14)
    assert record.state == PENDING
    assert record.failures[-1]['round'] == 14 and round(record.failures[-1]['figure'], 2) == 0.55


# ----------------------------------------------------------------------------- the gates
def test_gate_one_must_pass_for_any_adoption():
    ok, why = adoption_allowed('shared', gate(200, FAIL, 0.09, 1), gate(12, PASS), gate(5, PASS, 0.9, 3))
    assert ok is False and why == 'gate 1'


def test_an_evaluable_gate_three_failure_blocks_whatever_gate_one_says():
    ok, why = adoption_allowed('shared', gate(200, PASS, 0.01, 1), gate(12, PASS), gate(5, FAIL, 0.4, 3))
    assert ok is False and why == 'gate 3'


def test_gate_three_passes_vacuously_where_there_is_no_evidence():
    ok, _ = adoption_allowed('shared', gate(200, PASS, 0.01, 1), gate(12, PASS),
                             gate(0, NOT_EVALUABLE, float('nan'), 3))
    assert ok is True


def test_a_shared_candidate_is_adopted_with_gate_two_not_evaluable():
    ok, why = adoption_allowed('shared', gate(200, PASS, 0.01, 1), gate(4, NOT_EVALUABLE),
                               gate(0, NOT_EVALUABLE, float('nan'), 3))
    assert ok is True and why == ''


def test_a_local_candidate_waits_for_gate_two_to_be_evaluable():
    ok, why = adoption_allowed('local', gate(200, PASS, 0.01, 1), gate(4, NOT_EVALUABLE),
                               gate(0, NOT_EVALUABLE, float('nan'), 3))
    assert ok is False and why == 'insufficient validation'


def test_insufficient_validation_is_not_a_failure():
    # fewer than ten validation labels at acceptance leaves gate 2 not evaluable, which is
    # not recorded as a gate failure
    record = ClassRecord(cls=2, state=INFORMED)
    ok, why = adoption_allowed('local', gate(200, PASS, 0.01, 1), gate(6, NOT_EVALUABLE), gate(9, PASS, 0.9, 3))
    assert ok is False and why == 'insufficient validation'
    assert record.state == INFORMED and record.failures == []


# ----------------------------------------------------------------------------- persistence
def test_the_records_survive_the_round_trip_through_the_state_file():
    records = confirm({}, [0, 2, 4], 5)
    adopt(records[2], 'shared', 'c2:shared@r6:v1', gate(4, NOT_EVALUABLE), 8)
    records[4].record_failure(gate(12, FAIL, 0.6), 9, 'gate 2 failed')
    cstate = {}
    save_class_records(cstate, records)
    back = load_class_records(json.loads(json.dumps(cstate)))
    assert back[2].state == SHARED_PROVISIONAL and back[2].revision_id == 'c2:shared@r6:v1'
    assert back[4].state == PENDING and len(back[4].failures) == 1
    assert back[0].state == INFORMED and back[4].reason == 'gate 2 failed'


# ----------------------------------------------------------------------------- sync with the version
def test_version_zero_references_make_their_classes_local_from_this_client_s_own_rows():
    records = confirm({}, [0, 1], 4)
    assert records[0].state == INFORMED               # confirmation alone gives no reference
    sync_records(records, version(0, (0, 1), created_round=4), 4)
    assert records[0].state == LOCAL and records[0].source == 'historical'
    assert records[0].revision_id == 'c0:historical:v0' and records[0].adopted_round == 4


def test_a_refit_reference_updates_the_record_so_a_rollback_can_find_it():
    records = confirm({}, [0, 2], 4)
    v1 = version(1, (0, 2), revisions=carry_revisions(None, [0, 2], 1, 'local'))
    sync_records(records, v1, 5)
    assert records[2].revision_id == 'c2:local:v1'
    v2 = version(2, (0, 2), revisions=carry_revisions(v1, [2], 2, 'local'))
    sync_records(records, v2, 7)
    assert records[2].revision_id == 'c2:local:v2'     # not the stale v1 identity
    assert records[0].revision_id == 'c0:local:v1'     # untouched by the refit


def test_a_local_revision_taking_over_moves_a_shared_class_to_local():
    records = {2: ClassRecord(cls=2, state=SHARED_PROVISIONAL, source='shared',
                              revision_id='c2:shared@r6:v1')}
    v2 = version(2, (0, 2), revisions={2: ReferenceRevision(2, 'local', 2)})
    sync_records(records, v2, 9)
    assert records[2].state == LOCAL and records[2].source == 'local'


def test_a_pending_class_the_version_does_not_hold_is_left_alone():
    records = {4: ClassRecord(cls=4, state=PENDING, reason='held by rollback')}
    sync_records(records, version(2, (0, 1)), 9)
    assert records[4].state == PENDING and records[4].reason == 'held by rollback'


# ----------------------------------------------------------------------------- rollback
def build_store(tmp_path):
    """v0 holds 0 and 1 historically; v1 adds class 2; v2 adds class 4."""
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, (0, 1), seed=1)
    store.save(v0)
    v1 = version(1, (0, 1, 2), seed=2, revisions=carry_revisions(v0, [2], 1, 'local'))
    store.save(v1)
    v2 = version(2, (0, 1, 2, 4), seed=3, revisions=carry_revisions(v1, [4], 2, 'local'))
    store.save(v2)
    return store, v0, v1, v2


def test_the_revision_in_service_is_the_newest_one_not_rejected(tmp_path):
    store, _, _, _ = build_store(tmp_path)
    number, revision = revision_in_service(store, 2, 2, rejected=[])
    assert number == 2 and revision.revision_id == 'c2:local:v1'   # carried unchanged into v2
    assert revision_in_service(store, 2, 4, rejected=['c4:local:v2']) is None
    assert revision_in_service(store, 0, 2, rejected=[]) is None   # v1 is above the pointer


def test_a_rebuilt_candidate_keeps_what_it_can_and_names_what_it_cannot(tmp_path):
    store, _, _, _ = build_store(tmp_path)
    _, X, y = reference(1, (0, 1))
    feats = np.concatenate([X, np.random.default_rng(0).normal(9.0, 1.0, size=(60, 46))])
    y = np.concatenate([y, np.full(60, 4)]).astype(np.int64)
    from annotation import AnnotationLedger
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    cal_idx = np.arange(0, 60)
    rebuilt = rebuild_after_rollback(store, 2, 1, ['c4:local:v2'], feats, y, np.arange(0, 120),
                                     cal_idx, ledger, [0, 1], ST)
    assert rebuilt.fallback == 1
    assert 4 in rebuilt.dropped and 4 not in rebuilt.kept
    assert set(rebuilt.kept) >= {0, 1}
    assert rebuilt.reference is not None and 4 not in rebuilt.reference.means
    assert rebuilt.revisions[0].revision_id == 'c0:historical:v0'
    assert rebuilt.unsupported == sorted(rebuilt.kept)      # every kept region must be refilled


def test_the_rebuilt_threshold_excludes_the_calibration_labels_of_a_class_it_cannot_represent(tmp_path):
    store, _, _, _ = build_store(tmp_path)
    _, X, y = reference(1, (0, 1))
    rng = np.random.default_rng(0)
    far = rng.normal(40.0, 1.0, size=(60, 46))             # class 4, far from everything
    feats = np.concatenate([X, far])
    y = np.concatenate([y, np.full(60, 4)]).astype(np.int64)
    from annotation import AnnotationLedger
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    with_four = np.arange(0, 240)                          # historical rows plus the class 4 block
    rebuilt = rebuild_after_rollback(store, 2, 1, ['c4:local:v2'], feats, y, np.arange(0, 180),
                                     with_four, ledger, [0, 1], ST)
    assert 4 in rebuilt.excluded_cal or 4 in rebuilt.dropped
    # a threshold set on a population including class 4 would sit far above the known classes
    known_only = ReferenceStats(0.05).fit(X, y[:180], [0, 1])
    known_only.calibrate(X, ST.fpr)
    assert rebuilt.reference.threshold < known_only.threshold * 5


def test_no_fallback_snapshot_gives_no_rebuild(tmp_path):
    store, _, _, _ = build_store(tmp_path)
    from annotation import AnnotationLedger
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    _, X, y = reference(1, (0, 1))
    out = rebuild_after_rollback(store, 2, None, ['c0:historical:v0'], X, y, np.arange(0, 90),
                                 np.arange(90, 180), ledger, [0, 1], ST)
    assert out.reference is None and out.fallback is None and out.kept == []



# ----------------------------------------------------------------------------- shadow
def test_the_shadow_draws_on_its_own_generator_and_never_moves_the_live_one():
    from lifecycle import monitor_window, shadow_scores
    st = LifecycleSettings.from_config({'null_windows': 4, 'mmd_subsample': 100, 'min_region': 10})
    rng0 = np.random.default_rng(9)
    X = np.concatenate([rng0.normal(0, 1, size=(300, 46)),
                        rng0.normal(6, 1, size=(300, 46))]).astype(np.float32)
    y = np.array([0] * 300 + [1] * 300, dtype=np.int64)
    v = version(1, (0, 1), seed=4)
    v.ref = ReferenceStats(0.05).fit(X, y, [0, 1])
    v.ref.calibrate(X, 0.01)
    win, fit = np.arange(0, 200), np.arange(200, 600)

    live = np.random.default_rng(123)
    first = monitor_window(v, X, win, fit, st, live)
    without = live.random(5)

    again = np.random.default_rng(123)
    second = monitor_window(v, X, win, fit, st, again)
    shadow_scores(v, X, win, fit, st, seed=777, version_number=2)   # the shadow runs in between
    with_shadow = again.random(5)

    assert [r.flagged for r in first.regions] == [r.flagged for r in second.regions]
    assert np.array_equal(without, with_shadow), 'the shadow moved the live generator'


def test_the_shadow_reports_the_same_window_under_the_version_it_replaced():
    from lifecycle import shadow_scores
    st = LifecycleSettings.from_config({'null_windows': 4, 'mmd_subsample': 100, 'min_region': 10})
    rng = np.random.default_rng(11)
    X = np.concatenate([rng.normal(0, 1, size=(300, 46)),
                        rng.normal(6, 1, size=(300, 46))]).astype(np.float32)
    y = np.array([0] * 300 + [1] * 300, dtype=np.int64)
    old = version(1, (0,), seed=5)                 # a version that knows only class 0
    old.ref = ReferenceStats(0.05).fit(X[:300], y[:300], [0])
    old.ref.calibrate(X[:300], 0.01)
    comparison = shadow_scores(old, X, np.arange(300, 500), np.arange(0, 300), st, 7, version_number=2)
    assert comparison is not None and comparison.shadow == 1 and comparison.version == 2
    assert comparison.n == 200
    # the window is entirely class 1, which the shadow has no reference for
    assert comparison.flagged > 150
    metrics = comparison.as_metrics()
    assert metrics['shadow_version'] == 1 and metrics['shadow_win_n_total'] == 200
    assert any(k.startswith('shadow_win_flag_') for k in metrics)


def test_no_shadow_and_no_window_report_nothing():
    from lifecycle import shadow_scores
    st = LifecycleSettings.from_config({})
    assert shadow_scores(None, np.zeros((10, 46), np.float32), np.arange(5), np.arange(5), st, 1, 2) is None
    assert shadow_scores(version(0), np.zeros((10, 46), np.float32), np.empty(0, dtype=np.int64),
                         np.arange(5), st, 1, 2) is None


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
