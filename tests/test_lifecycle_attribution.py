"""
Alarm attribution and the combined alarm rule: an alarming region's annotations say what
raised it, and the pooled rule and the locally sensitive rule are calibrated and run as
one.

    python -m pytest tests/test_lifecycle_attribution.py
"""
import json

import numpy as np
import pytest

from annotation import (AnnotationLedger, DetectorVersion, ReferenceRevision, ReferenceStats)
from lifecycle import (ADAPTATION, ATTRIBUTION_CODES, ATTRIBUTION_NAMES, Attribution,
                       DISCOVERY_ATTR, MIXED, MISMATCH_ATTR, UNRESOLVED_ATTR, attribute_region,
                       close_attributions, detector_composition, open_attribution,
                       resolve_attribution)

D = 46


def build(tmp_path, classes=(0, 1), means=None, revisions=None):
    """A version whose routing sends each class to its own region, so a test can put
    annotated labels in a region by choosing their class."""
    means = means or {0: 0.0, 1: 20.0, 2: 40.0, 4: -20.0}
    rng = np.random.default_rng(2)
    blocks = [(c, means[c]) for c in sorted(means)]
    X = np.concatenate([rng.normal(m, 0.3, size=(120, D)) for _, m in blocks]).astype(np.float32)
    y = np.concatenate([np.full(120, c) for c, _ in blocks]).astype(np.int64)
    index = {c: np.arange(i * 120, (i + 1) * 120) for i, (c, _) in enumerate(blocks)}

    ref = ReferenceStats(0.05)
    ref.classes = [int(c) for c in classes]
    ref.means = {int(c): X[index[c]].mean(0).astype(np.float64) for c in classes}
    centred = np.concatenate([X[index[c]] - ref.means[c] for c in classes]).astype(np.float64)
    cov = np.cov(centred, rowvar=False)
    cov = 0.95 * cov + 0.05 * (np.trace(cov) / D) * np.eye(D)
    ref.precision = np.linalg.inv(cov)
    ref.calibrate(X[np.concatenate([index[c] for c in classes])], 0.01)

    # weights that route by nearest configured centre, so region == class
    W1 = np.zeros((D, 50), np.float32); W1[:, 0] = 1.0
    centres = sorted(means)
    W3 = np.zeros((25, len(centres) + 1), np.float32)
    b3 = np.zeros(len(centres) + 1, np.float32)
    for i, c in enumerate(centres):
        W3[0, i + 1] = means[c]
        b3[i + 1] = -0.5 * means[c] ** 2
    weights = [W1, np.zeros(50, np.float32), np.eye(50, 25, dtype=np.float32),
               np.zeros(25, np.float32), W3, b3]
    neuron_class = {i + 1: c for i, c in enumerate(centres)}
    version = DetectorVersion(1, ref, weights, 1.0, {}, 3, list(classes), neuron_class,
                              revisions=revisions or {int(c): ReferenceRevision(int(c), 'historical', 0)
                                                      for c in classes})
    return X, y, index, version


def ledger_with(tmp_path, index, y, entries, use='train', version=-1):
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    for cls, n in entries.items():
        idx = index[cls][:n]
        ledger.add(idx, y[idx], 6, 'candidate', [use] * len(idx), version=version, purpose='investigation')
    return ledger


def region_of(version, X, index, cls):
    values, counts = np.unique(version.route(X[index[cls]]), return_counts=True)
    return int(values[counts.argmax()])


# ----------------------------------------------------------------------------- attribution
def test_a_region_with_no_annotations_is_unresolved(tmp_path):
    X, y, index, version = build(tmp_path)
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    out = attribute_region(version, X, ledger, region_of(version, X, index, 1), [0, 1])
    assert out.attribution == UNRESOLVED_ATTR and out.labels == {}


def test_annotations_of_no_confirmed_class_are_a_discovery(tmp_path):
    X, y, index, version = build(tmp_path)
    region = region_of(version, X, index, 2)
    ledger = ledger_with(tmp_path, index, y, {2: 12})
    out = attribute_region(version, X, ledger, region, [0, 1])
    assert out.attribution == DISCOVERY_ATTR and out.labels == {2: 12}
    assert out.confirmed == [0, 1]


def test_a_confirmed_class_the_version_has_no_reference_for_is_adaptation(tmp_path):
    X, y, index, version = build(tmp_path)
    region = region_of(version, X, index, 2)
    ledger = ledger_with(tmp_path, index, y, {2: 12})
    out = attribute_region(version, X, ledger, region, [0, 1, 2])   # confirmed, no reference here
    assert out.attribution == ADAPTATION
    assert out.composition == {0: 'historical', 1: 'historical'}


def test_a_reference_that_flags_its_own_class_is_a_mismatch(tmp_path):
    # the version holds a reference for class 2 built somewhere else entirely, so this
    # site's own class 2 traffic is flagged under it
    X, y, index, version = build(tmp_path, classes=(0, 1))
    version.ref.means[2] = np.full(D, 200.0)
    version.ref.classes.append(2)
    version.known.append(2)
    version.revisions[2] = ReferenceRevision(2, 'shared', 1, published_round=5)
    region = region_of(version, X, index, 2)
    # twelve validation-use labels drawn under this version, all flagged: the population
    # the reading is decided on
    ledger = ledger_with(tmp_path, index, y, {2: 12}, use='val', version=version.number)
    out = attribute_region(version, X, ledger, region, [0, 1, 2])
    assert out.attribution == MISMATCH_ATTR
    assert out.readings[2] == {'reading': MISMATCH_ATTR, 'n': 12, 'flagged': 12}
    assert out.composition[2] == 'shared'


def test_more_than_one_reading_is_mixed(tmp_path):
    X, y, index, version = build(tmp_path)
    # both class 2 (confirmed, no reference: adaptation) and class 4 (not confirmed:
    # discovery) annotated in the same region
    region = region_of(version, X, index, 2)
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    idx2 = index[2][:8]
    ledger.add(idx2, y[idx2], 6, 'candidate', ['train'] * 8, purpose='investigation')
    moved = index[4][:6]
    ledger.add(moved, np.full(6, 4), 6, 'candidate', ['train'] * 6, purpose='investigation')
    # class 4's samples route to their own region, so put the region question to class 2's
    out = attribute_region(version, X, ledger, region, [0, 1, 2])
    assert out.attribution == ADAPTATION            # only class 2 is in this region
    both = attribute_region(version, X, ledger, region_of(version, X, index, 4), [0, 1, 2])
    assert both.attribution == DISCOVERY_ATTR


def test_a_region_holding_a_confirmed_class_is_never_called_a_discovery(tmp_path):
    """Unconfirmed traffic annotated inside a region that holds a confirmed class is a
    discovery. The attribution comes from the annotations, never from reference membership
    alone."""
    X, y, index, version = build(tmp_path, classes=(0, 1))
    region = region_of(version, X, index, 1)        # a region whose class the version knows
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    # unconfirmed traffic annotated inside that region
    idx = index[1][:10]
    ledger.add(idx, np.full(10, 7), 6, 'candidate', ['train'] * 10, purpose='investigation')
    out = attribute_region(version, X, ledger, region, [0, 1])
    assert out.attribution == DISCOVERY_ATTR and out.labels == {7: 10}
    assert 1 in out.composition                     # the region's own class is still known


def test_annotations_a_reference_covers_leave_the_alarm_unresolved(tmp_path):
    """The region's annotations are all of a class its own reference covers and does not
    flag. None of the named readings applies: the annotations have not identified what
    raised the alarm, which is what unresolved means here."""
    X, y, index, version = build(tmp_path, classes=(0, 1))
    region = region_of(version, X, index, 1)
    ledger = ledger_with(tmp_path, index, y, {1: 12})
    out = attribute_region(version, X, ledger, region, [0, 1])
    assert out.labels == {1: 12} and out.kinds == []
    assert out.attribution == UNRESOLVED_ATTR


def test_the_detector_composition_names_where_each_reference_came_from(tmp_path):
    X, y, index, version = build(tmp_path, classes=(0, 1))
    version.revisions[1] = ReferenceRevision(1, 'shared', 2, published_round=7)
    assert detector_composition(version) == {0: 'historical', 1: 'shared'}


# ----------------------------------------------------------------------------- both records
def test_the_attribution_at_the_alarm_and_the_one_annotations_resolve_are_both_kept():
    cstate = {}
    at_alarm = Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {0: 'historical'})
    entry = open_attribution(cstate, 2, 6, at_alarm, version_number=1)
    assert entry['operational']['attribution'] == UNRESOLVED_ATTR and entry['alarm_round'] == 6

    resolved = Attribution(2, MISMATCH_ATTR, {2: 14}, [0, 1, 2], {2: 'shared'})
    entry = resolve_attribution(cstate, 2, 9, resolved, version_number=1)
    assert entry['final']['attribution'] == MISMATCH_ATTR and entry['final_round'] == 9
    assert entry['operational']['attribution'] == UNRESOLVED_ATTR, 'the operational record was overwritten'
    assert entry['alarm_round'] == 6

    again = resolve_attribution(cstate, 2, 11, Attribution(2, ADAPTATION, {2: 20}, [0, 1, 2], {}), 1)
    assert again['operational']['attribution'] == UNRESOLVED_ATTR
    assert again['final']['attribution'] == ADAPTATION and again['final_round'] == 11


def test_every_reading_is_kept_so_discovery_evidence_survives_confirmation():
    """A class labelled before the federation confirms it reads as a discovery in that round
    and as an adaptation in the next. The revision must not erase the first reading."""
    cstate = {}
    open_attribution(cstate, 2, 6, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    resolve_attribution(cstate, 2, 6, Attribution(2, DISCOVERY_ATTR, {7: 12}, [0, 1], {}), 1)
    resolve_attribution(cstate, 2, 7, Attribution(2, ADAPTATION, {7: 12}, [0, 1, 7], {}), 1)
    entry = cstate['attributions'][0]
    readings = [(r['round'], r['attribution']) for r in entry['readings']]
    assert (6, DISCOVERY_ATTR) in readings, 'the discovery reading was lost to the revision'
    assert readings[-1] == (7, ADAPTATION)
    assert entry['final']['attribution'] == ADAPTATION


def test_a_second_alarm_in_a_region_does_not_inherit_the_first_record():
    cstate = {}
    open_attribution(cstate, 2, 6, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    resolve_attribution(cstate, 2, 6, Attribution(2, DISCOVERY_ATTR, {7: 12}, [0, 1], {}), 1)
    close_attributions(cstate, alarming=[])                 # the region goes quiet
    assert cstate['attributions'][0]['open'] is False
    open_attribution(cstate, 2, 12, Attribution(2, MISMATCH_ATTR, {2: 8}, [0, 1, 2], {}), 1)
    assert len(cstate['attributions']) == 2
    first, second = cstate['attributions']
    assert first['operational']['attribution'] == UNRESOLVED_ATTR
    assert second['operational']['attribution'] == MISMATCH_ATTR and second['alarm_round'] == 12
    assert first['id'] != second['id']


def test_a_new_detector_version_opens_a_new_record_for_the_same_region():
    cstate = {}
    open_attribution(cstate, 2, 6, Attribution(2, ADAPTATION, {2: 5}, [0, 1, 2], {}), 1)
    # adoption or rollback puts a different version under the same region
    open_attribution(cstate, 2, 7, Attribution(2, MISMATCH_ATTR, {2: 9}, [0, 1, 2], {}), 3)
    assert len(cstate['attributions']) == 2
    assert [e['version'] for e in cstate['attributions']] == [1, 3]
    assert cstate['attributions'][1]['operational']['attribution'] == MISMATCH_ATTR


def test_a_region_that_keeps_alarming_keeps_one_record():
    cstate = {}
    open_attribution(cstate, 2, 6, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    close_attributions(cstate, alarming=[2])                # still alarming
    open_attribution(cstate, 2, 7, Attribution(2, DISCOVERY_ATTR, {7: 4}, [0, 1], {}), 1)
    assert len(cstate['attributions']) == 1
    assert cstate['attributions'][0]['alarm_round'] == 6


def test_every_attribution_has_a_scalar_code_for_the_metrics():
    assert set(ATTRIBUTION_CODES) == {UNRESOLVED_ATTR, DISCOVERY_ATTR, ADAPTATION,
                                      MISMATCH_ATTR, MIXED}
    assert all(ATTRIBUTION_NAMES[v] == k for k, v in ATTRIBUTION_CODES.items())


# ----------------------------------------------------------------------------- the combined rule
def combined(pooled, largest, alarm_k, alarm_k_local):
    """The rule as improved_server applies it, for the calibration arithmetic below."""
    by_pooled, by_local = pooled > alarm_k, largest > (alarm_k_local if alarm_k_local is not None
                                                       else float('inf'))
    if not (by_pooled or by_local):
        return None
    return 'pooled' if not by_local else ('local' if not by_pooled else 'both')


def test_the_local_half_is_off_when_no_threshold_is_set():
    assert combined(2.0, 40.0, 3.0, None) is None       # the pooled rule alone
    assert combined(4.0, 40.0, 3.0, None) == 'pooled'


def test_one_client_far_above_the_rest_alarms_only_under_the_local_rule():
    # one client at z 8 among nine at zero pools to about 2.5 and does not alarm
    zs = np.array([8.0] + [0.0] * 9)
    w = np.full(10, 200.0)
    pooled = float((w * zs).sum() / np.sqrt((w * w).sum()))
    assert pooled < 3.0
    assert combined(pooled, float(zs.max()), 3.0, None) is None
    assert combined(pooled, float(zs.max()), 3.0, 5.0) == 'local'


def test_the_rule_names_which_half_fired():
    assert combined(9.0, 1.0, 3.0, 5.0) == 'pooled'
    assert combined(1.0, 9.0, 3.0, 5.0) == 'local'
    assert combined(9.0, 9.0, 3.0, 5.0) == 'both'


def test_the_local_threshold_is_the_largest_single_client_z_plus_the_margin():
    """`alarm_k_local` is the smallest value at which the combined rule raises no alarm in
    the calibration runs, plus the same 0.5 margin the pooled threshold takes. The runs are
    known-only, so the largest single-client z they produced is that value."""
    calibration = [(2.1, 3.4), (1.8, 4.2), (2.4, 3.9)]      # (pooled, largest) per run
    alarm_k = round(max(p for p, _ in calibration) + 0.5, 2)
    largest = max(l for _, l in calibration)
    alarm_k_local = round(largest + 0.5, 2)
    assert alarm_k == 2.9 and alarm_k_local == 4.7
    for pooled, single in calibration:
        assert combined(pooled, single, alarm_k, alarm_k_local) is None
    # a hair below the margin and the calibration runs would alarm on themselves
    assert any(combined(p, l, alarm_k, largest - 0.01) is not None for p, l in calibration)


# --------------------------------------------- the server reports attribution with the alarm
def server_round_with(zs, alarm_k, alarm_k_local):
    """One round of the server's pooling, with each client reporting its own z for region 1
    and its attribution of that region."""
    import logging
    import improved_server as srv
    from knowledge import ClientKnowledgeState
    srv._server_logger = logging.getLogger('attribution-test')
    srv._server_logger.addHandler(logging.NullHandler())
    srv._server_logger.propagate = False
    srv._annotation_state_dir = None
    srv._annotation_enabled = False
    srv._client_knowledge_state = ClientKnowledgeState([0, 1], dataset_num_classes=8)
    srv._pending_fit_reports = [{'win_n_1': 200, 'win_zr_1': z, 'win_zm_1': -99.0, 'attr_1': a,
                                 'attr_pre_1': p if p is not None else a,
                                 'monitoring_round': 5, 'win_n_total': 200}
                                for z, a, p in [(t + (None,))[:3] for t in zs]]
    srv._annotation_cfg = {'alarm_k': alarm_k, 'alarm_k_local': alarm_k_local, 'min_region': 50,
                           'min_consistent': 30, 'confirmation_window_rounds': 2,
                           'learning_rounds': 4, 'trigger': 'alarm'}
    metrics, _ = srv._process_annotation_reports(8)
    return metrics


def test_a_pooled_alarm_carries_the_attribution_though_no_client_crossed_its_own_threshold():
    # six clients mildly above: the pooled statistic alarms, none crosses the local threshold
    metrics = server_round_with([(4.0, ATTRIBUTION_CODES[ADAPTATION])] * 6, 3.0, 9.0)
    assert metrics['ann_alarm'] is True
    assert metrics['ann_rule_rate_1'] == 1                      # pooled
    assert metrics['ann_attr_adaptation_1'] == 6
    assert not any(k.startswith('ann_attr_discovery') for k in metrics)


def test_a_local_alarm_carries_the_attribution_of_the_client_that_raised_it():
    # one client far above nine at zero: the pooled statistic does not alarm, the local does
    zs = [(9.0, ATTRIBUTION_CODES[DISCOVERY_ATTR])] + [(0.0, ATTRIBUTION_CODES[UNRESOLVED_ATTR])] * 9
    metrics = server_round_with(zs, 3.0, 5.0)
    assert metrics['ann_alarm'] is True
    assert metrics['ann_z_rate_1'] < 3.0                        # the pooled half did not fire
    assert metrics['ann_rule_rate_1'] == 2                      # local
    assert metrics['ann_attr_discovery_1'] == 1 and metrics['ann_attr_unresolved_1'] == 9


def test_the_alarm_is_reported_split_by_attribution_so_a_mismatch_is_visible_as_one():
    metrics = server_round_with([(9.0, ATTRIBUTION_CODES[MISMATCH_ATTR])] * 6, 3.0, 5.0)
    assert metrics['ann_rule_rate_1'] == 3                      # both halves
    assert metrics['ann_attr_mismatch_1'] == 6


def test_a_quiet_round_reports_no_attribution_breakdown():
    metrics = server_round_with([(0.5, ATTRIBUTION_CODES[UNRESOLVED_ATTR])] * 6, 3.0, 5.0)
    assert metrics['ann_alarm'] is False
    assert not any(k.startswith('ann_attr_') for k in metrics)


def test_a_pooled_only_alarm_keeps_both_readings_of_the_round_that_drew_the_labels():
    """The pooled statistic alarms with no client crossing its own threshold, and this
    round's draw turns the region from unresolved to a discovery. Both readings must reach
    the server: what was known when the alarm was raised, and what the annotations made of
    it."""
    zs = [(4.0, ATTRIBUTION_CODES[DISCOVERY_ATTR], ATTRIBUTION_CODES[UNRESOLVED_ATTR])] * 6
    metrics = server_round_with(zs, 3.0, 9.0)
    assert metrics['ann_alarm'] is True and metrics['ann_rule_rate_1'] == 1     # pooled only
    assert metrics['ann_attr_pre_unresolved_1'] == 6, 'the reading before the draws was lost'
    assert metrics['ann_attr_discovery_1'] == 6
    assert 'ann_attr_unresolved_1' not in metrics
    assert 'ann_attr_pre_discovery_1' not in metrics


def test_the_two_readings_are_reported_separately_and_neither_stands_for_the_other():
    zs = [(9.0, ATTRIBUTION_CODES[MISMATCH_ATTR], ATTRIBUTION_CODES[ADAPTATION])] * 4
    metrics = server_round_with(zs, 3.0, 5.0)
    assert metrics['ann_attr_pre_adaptation_1'] == 4
    assert metrics['ann_attr_mismatch_1'] == 4


# --------------------------------------------- one record per alarm, per detector version
def test_a_version_change_closes_the_event_and_a_rollback_opens_a_fresh_one():
    """Three rounds: an alarm under v1, adoption to v2, then a rollback back to v1.
    The v1 event must not be reopened, and the round-4 evidence must not land on it."""
    from lifecycle import close_stale_attributions
    cstate = {}

    close_stale_attributions(cstate, 1)
    first = open_attribution(cstate, 2, 3, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    resolve_attribution(cstate, 2, 3, Attribution(2, DISCOVERY_ATTR, {7: 5}, [0, 1], {}), 1)
    assert first['id'] == 'r2-v1-m3'

    # round 4: adoption puts v2 under the region
    closed = close_stale_attributions(cstate, 2)
    assert closed == ['r2-v1-m3'], closed
    second = open_attribution(cstate, 2, 4, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1, 7], {}), 2)
    resolve_attribution(cstate, 2, 4, Attribution(2, ADAPTATION, {7: 9}, [0, 1, 7], {}), 2)
    assert second['id'] == 'r2-v2-m4'

    # round 5: a rollback puts v1 back
    closed = close_stale_attributions(cstate, 1)
    assert closed == ['r2-v2-m4'], closed
    third = open_attribution(cstate, 2, 5, Attribution(2, MISMATCH_ATTR, {2: 4}, [0, 1, 7], {}), 1)
    assert third['id'] == 'r2-v1-m5', 'the rollback reused the first event'
    assert third is not first

    records = {e['id']: e for e in cstate['attributions']}
    assert set(records) == {'r2-v1-m3', 'r2-v2-m4', 'r2-v1-m5'}
    assert [records[i]['open'] for i in ('r2-v1-m3', 'r2-v2-m4', 'r2-v1-m5')] == [False, False, True]
    # each event keeps its own operational reading and its own evidence
    assert records['r2-v1-m3']['final']['attribution'] == DISCOVERY_ATTR
    assert records['r2-v2-m4']['final']['attribution'] == ADAPTATION
    assert records['r2-v1-m5']['operational']['attribution'] == MISMATCH_ATTR


def test_evidence_is_resolved_against_the_event_of_the_version_in_service():
    from lifecycle import close_stale_attributions
    cstate = {}
    open_attribution(cstate, 2, 3, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    close_stale_attributions(cstate, 2)
    open_attribution(cstate, 2, 4, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 2)
    close_stale_attributions(cstate, 1)
    open_attribution(cstate, 2, 5, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)

    entry = resolve_attribution(cstate, 2, 5, Attribution(2, MISMATCH_ATTR, {2: 7}, [0, 1], {}), 1)
    assert entry['id'] == 'r2-v1-m5', entry['id']
    by_id = {e['id']: e for e in cstate['attributions']}
    assert by_id['r2-v2-m4']['final']['attribution'] == UNRESOLVED_ATTR, 'the wrong event was revised'
    assert by_id['r2-v1-m3']['final']['attribution'] == UNRESOLVED_ATTR


def test_a_region_with_no_event_under_this_version_resolves_nothing():
    cstate = {}
    open_attribution(cstate, 2, 3, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    assert resolve_attribution(cstate, 2, 4, Attribution(2, DISCOVERY_ATTR, {7: 2}, [0, 1], {}), 9) is None
    assert resolve_attribution(cstate, 5, 4, Attribution(5, DISCOVERY_ATTR, {7: 2}, [0, 1], {}), 1) is None


def test_a_rollback_with_no_new_alarm_revises_nothing():
    """v1 raises an event, v2 replaces it, then a rollback restores v1 in a quiet window.
    The sealed event takes no later evidence, although its region and version match."""
    from lifecycle import close_stale_attributions
    cstate = {}
    close_stale_attributions(cstate, 1)
    open_attribution(cstate, 2, 3, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    resolve_attribution(cstate, 2, 3, Attribution(2, DISCOVERY_ATTR, {7: 5}, [0, 1], {}), 1)

    close_stale_attributions(cstate, 2)             # round 4: v2 replaces v1
    close_stale_attributions(cstate, 1)             # round 5: a rollback restores v1

    out = resolve_attribution(cstate, 2, 5, Attribution(2, ADAPTATION, {7: 9}, [0, 1, 7], {}), 1)
    assert out is None, 'a sealed event took later evidence'
    entry = cstate['attributions'][0]
    assert entry['sealed'] is True and entry['open'] is False
    assert entry['final']['attribution'] == DISCOVERY_ATTR and entry['final_round'] == 3
    assert len(entry['readings']) == 2               # unresolved at the alarm, then discovery


def test_a_quiet_window_within_one_stretch_of_service_still_takes_its_evidence():
    """The alarm ending is not the event ending: annotations that arrive afterwards, under
    the same version and the same stretch, still resolve it."""
    cstate = {}
    open_attribution(cstate, 2, 3, Attribution(2, UNRESOLVED_ATTR, {}, [0, 1], {}), 1)
    close_attributions(cstate, alarming=[])          # the region goes quiet, no version change
    entry = resolve_attribution(cstate, 2, 4, Attribution(2, DISCOVERY_ATTR, {7: 6}, [0, 1], {}), 1)
    assert entry is not None and entry['id'] == 'r2-v1-m3'
    assert entry['final']['attribution'] == DISCOVERY_ATTR and entry['final_round'] == 4
    assert entry['open'] is False and entry.get('sealed') is False


def test_a_version_that_returns_begins_a_new_stretch():
    from lifecycle import close_stale_attributions, service_period
    cstate = {}
    assert service_period(cstate, 1) == 1
    assert service_period(cstate, 1) == 1            # the same version, the same stretch
    assert service_period(cstate, 2) == 2
    assert service_period(cstate, 1) == 3            # back to v1: a new stretch, not the first
    open_attribution(cstate, 2, 5, Attribution(2, MISMATCH_ATTR, {2: 3}, [0, 1], {}), 1)
    assert cstate['attributions'][0]['period'] == 3
    close_stale_attributions(cstate, 1)              # no change: the stretch stands
    assert cstate['attributions'][0]['sealed'] is False


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))


# ------------------------------------------------- the reading each class supports
def test_a_mixed_region_keeps_the_reading_each_annotated_class_supports(tmp_path):
    """
    A region's one word is a summary. Recovery asks whether the class being accommodated is
    one of the classes that raised the alarm, and `mixed` cannot answer
    that, so the per-class readings are kept beside it.
    """
    X, y, index, version = build(tmp_path, classes=(0, 1))
    version.ref.means[1] = np.full(D, 200.0)          # a shared reference that misses this site
    version.revisions[1] = ReferenceRevision(1, 'shared', 1, published_round=5)
    region = region_of(version, X, index, 1)
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    own = index[1][:10]
    # ten validation-use labels drawn under this version, all flagged: a mismatch
    ledger.add(own, y[own], 6, 'candidate', ['val'] * 10, version=version.number, purpose='investigation')
    unconfirmed = index[1][10:20]
    ledger.add(unconfirmed, np.full(10, 7), 6, 'candidate', ['train'] * 10, purpose='investigation')

    out = attribute_region(version, X, ledger, region, [0, 1])
    assert out.attribution == MIXED
    assert out.by_class == {1: MISMATCH_ATTR, 7: DISCOVERY_ATTR}
    assert sorted(out.kinds) == sorted({MISMATCH_ATTR, DISCOVERY_ATTR})


def test_a_single_reading_still_names_the_class_that_supports_it(tmp_path):
    X, y, index, version = build(tmp_path, classes=(0, 1))
    region = region_of(version, X, index, 2)
    ledger = ledger_with(tmp_path, index, y, {2: 12})
    out = attribute_region(version, X, ledger, region, [0, 1, 2])
    assert out.attribution == ADAPTATION and out.by_class == {2: ADAPTATION}


def test_the_readings_travel_into_the_event_record_the_report_reads(tmp_path):
    X, y, index, version = build(tmp_path, classes=(0, 1))
    region = region_of(version, X, index, 2)
    ledger = ledger_with(tmp_path, index, y, {2: 12})
    out = attribute_region(version, X, ledger, region, [0, 1, 2])
    cstate = {}
    entry = open_attribution(cstate, region, 7, out, 1)
    assert entry['final']['by_class'] == {'2': ADAPTATION}
    assert json.loads(json.dumps(cstate))['attributions'][0]['final']['by_class'] == {'2': ADAPTATION}
