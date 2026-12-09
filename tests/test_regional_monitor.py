"""
Procedure version 2 inside the method: the detector version built from the split calibration
rows, the regional evidence in the monitor, support gained from acquired labels, the alarm
rule that only the federation's calibrated decision drives, the exception that cannot spend,
the server's region-window score against `alarm_tau`, and the conformal record.

    python -m pytest tests/test_regional_monitor.py
"""
import json
import math
import types

import numpy as np
import pytest

import improved_server as srv
import regional_evidence as rev
import set_alarm_k
from annotation import AnnotationLedger, DetectorVersion, SnapshotStore, rate_supported
from lifecycle import (AlarmRule, ClassStatus, LifecycleSettings, RegionWindow, build_version,
                       fully_supported, initial_reference, initial_revisions, monitor_window,
                       refresh_provisional_baselines, region_supported, threshold_rows,
                       validation_targets)

EVIDENCE = rev.EvidenceSettings().as_dict()


def settings(**over):
    acfg = {'evidence': dict(EVIDENCE), 'fpr': 0.01, 'min_region_audit': 3}
    acfg.update(over)
    return LifecycleSettings.from_config(acfg)


def data(seed=0, per_class=400, classes=(0, 1, 2)):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(3.0 * c, 1.0, size=(per_class, 46)) for c in classes]).astype(np.float32)
    y = np.concatenate([np.full(per_class, c) for c in classes]).astype(np.int64)
    return X, y


def weights_for(classes, seed=0):
    """A router whose output k is class classes[k]: the first feature, thresholded."""
    rng = np.random.default_rng(seed)
    W1 = np.zeros((46, 50), np.float32); W1[0, 0] = 1.0
    b1 = np.zeros(50, np.float32)
    W2 = np.zeros((50, 25), np.float32); W2[0, 0] = 1.0
    b2 = np.zeros(25, np.float32)
    k = len(classes)
    W3 = np.zeros((25, k), np.float32)
    b3 = np.zeros(k, np.float32)
    for j, c in enumerate(classes):
        # logit_j = c * h - c^2 * 1.5, maximised at the class whose centre 3c is nearest h
        W3[0, j] = 3.0 * c
        b3[j] = -4.5 * c * c
    return [W1, b1, W2, b2, W3, b3]


def v2_version(st, seed=0, classes=(0, 1, 2)):
    X, y = data(seed, classes=classes)
    idx = np.arange(len(y))
    fit_idx, cal_idx = idx[::2], idx[1::2]
    ref = initial_reference(X, y, fit_idx, cal_idx, list(classes), st)
    ledger = AnnotationLedger('/nonexistent/ledger.json')
    v = build_version(0, ref, weights_for(classes), {j: c for j, c in enumerate(classes)}, X, y,
                      fit_idx, cal_idx, st, 1000, np.random.default_rng(1), 4, ledger,
                      initial_revisions(ref.classes))
    return v, X, y, fit_idx, cal_idx


# ----------------------------------------------------------------------------- the version
def test_the_threshold_is_fitted_on_half_a_and_the_counts_come_from_half_b():
    st = settings()
    v, X, y, fit_idx, cal_idx = v2_version(st)
    a, b = rev.split_calibration(cal_idx)
    assert np.array_equal(threshold_rows(cal_idx, st), cal_idx[~rev.in_half_b(cal_idx)])
    expect = float(np.quantile(v.ref.score(X[a]), 0.99))
    assert v.ref.threshold == pytest.approx(expect)
    region_b = v.route(X[b])
    flag_b = v.ref.score(X[b]) >= v.ref.threshold
    for r in (0, 1, 2):
        assert v.null[r]['N'] == int((region_b == r).sum()) == v.null[r]['M']
        assert v.null[r]['F'] == int((flag_b & (region_b == r)).sum())
        assert np.array_equal(np.sort(v.reference_rows[r]), np.sort(b[region_b == r]))
    assert v.regional_tests and v.evidence == EVIDENCE


def test_version_one_thresholds_still_use_every_calibration_row():
    st = LifecycleSettings.from_config({'fpr': 0.01})
    rows = np.arange(100)
    assert np.array_equal(threshold_rows(rows, st), rows)


def test_the_version_identity_binds_the_reference_rows_and_survives_a_snapshot(tmp_path):
    st = settings()
    v, *_ = v2_version(st)
    store = SnapshotStore(str(tmp_path), 0)
    vid = store.save(v)
    back = store.load(0)
    assert back.version_id == vid and back.regional_tests
    assert all(np.array_equal(back.reference_rows[r], v.reference_rows[r]) for r in v.reference_rows)
    other = DetectorVersion.load(store.path(0))
    other.reference_rows = {r: rows[:-1] if len(rows) else rows for r, rows in other.reference_rows.items()}
    assert other.version_id != vid
    frozen = v.frozen()
    assert all(frozen.null[r]['N'] == v.null[r]['N'] for r in v.null)


# ----------------------------------------------------------------------------- the monitor
def test_the_monitor_reports_evidence_and_reasons_for_every_region():
    st = settings()
    v, X, y, fit_idx, cal_idx = v2_version(st)
    window = np.arange(0, len(y), 3)
    report = monitor_window(v, X, window, fit_idx, st, np.random.default_rng(0), seed=42, cid=3,
                            server_round=5)
    by_region = {rw.region: rw for rw in report.regions}
    assert set(by_region) == set(v.regions)
    for r in (0, 1, 2):
        rw = by_region[r]
        assert rw.rate_reason == rev.OK and math.isfinite(rw.lp_rate) and rw.lp_rate <= 0
        assert rw.mmd_reason == rev.OK and math.isfinite(rw.lp_mmd)
        assert (rw.N, rw.F, rw.M) == (v.null[r]['N'], v.null[r]['F'], v.null[r]['M'])
    assert by_region[-1].rate_reason == rev.NO_ROWS and not by_region[-1].has_evidence
    again = monitor_window(v, X, window, fit_idx, st, np.random.default_rng(99), seed=42, cid=3,
                           server_round=5)
    # the evidence depends on the run seed, the client, the region and the round, and on no
    # other generator
    assert [rw.lp_mmd for rw in again.regions] == [rw.lp_mmd for rw in report.regions]


def test_a_region_below_its_supports_has_no_evidence_and_says_why():
    st = settings()
    v, X, y, fit_idx, cal_idx = v2_version(st)
    v.null[2].update(N=20, F=0, M=20)
    v.reference_rows[2] = v.reference_rows[2][:20]
    report = monitor_window(v, X, np.arange(0, len(y), 3), fit_idx, st, np.random.default_rng(0),
                            seed=1, cid=0, server_round=4)
    rw = {r.region: r for r in report.regions}[2]
    assert rw.rate_reason == rev.INSUFFICIENT_CALIBRATION and rw.mmd_reason == rev.INSUFFICIENT_CALIBRATION
    assert not rw.has_evidence and not region_supported(rw, 50)


def test_acquired_labels_of_half_b_add_support_only_where_the_history_lacks_it():
    st = settings()
    v, X, y, fit_idx, cal_idx = v2_version(st)
    v.null[2].update(N=10, F=0, M=10)
    v.reference_rows[2] = v.reference_rows[2][:10]
    assert not rate_supported(v.null[2]) and not fully_supported(v.null[2])
    ledger = AnnotationLedger('/nonexistent/ledger.json')
    # uniform audit calibration labels of known classes from a later window
    stream = np.arange(len(y))[np.arange(len(y)) % 7 == 0]
    ledger.add(stream, y[stream], 5, 'audit', uses=['cal'] * len(stream))
    changed = refresh_provisional_baselines(v, X, ledger, st.min_region_audit)
    assert changed == [2]
    entry = v.null[2]
    added = np.asarray(entry['aug_rows'])
    assert rev.in_half_b(added).all() and len(added) == entry['cal_n']
    N, F, M, rate_ok, mmd_ok = rev.effective_support(entry)
    assert N == 10 + entry['cal_n'] and M == 10 + len(added)
    assert rate_supported(entry) == rate_ok
    # a region with historical support for both statistics takes none
    assert 'aug_rows' not in v.null[0] and 'aug_rows' not in v.null[1]


def test_no_label_means_no_change_to_a_versions_support():
    st = settings()
    v, X, *_ = v2_version(st)
    before = json.dumps({r: {k: e[k] for k in DetectorVersion.EVIDENCE_KEYS} for r, e in v.null.items()},
                        sort_keys=True)
    assert refresh_provisional_baselines(v, X, AnnotationLedger('/nonexistent/l.json'), st.min_region_audit) == []
    after = json.dumps({r: {k: e[k] for k in DetectorVersion.EVIDENCE_KEYS} for r, e in v.null.items()},
                       sort_keys=True)
    assert before == after


# ----------------------------------------------------------------------------- the alarm rule
def _rw(region, lp_rate=float('nan'), lp_mmd=float('nan'), n=100):
    return RegionWindow(region=region, key=str(region), n=n, flagged=0, mmd=float('nan'),
                        z_rate=float('nan'), z_mmd=float('nan'), rate_ok=True, mmd_ok=True,
                        provisional=False, cal_n=0, tag='', lp_rate=lp_rate, lp_mmd=lp_mmd,
                        rate_reason=rev.OK if math.isfinite(lp_rate) else rev.NO_ROWS,
                        mmd_reason=rev.OK if math.isfinite(lp_mmd) else rev.NO_ROWS)


def test_no_client_evidence_alone_raises_an_alarm():
    rule = AlarmRule.from_config({'evidence': EVIDENCE, 'alarm_tau': -3.0})
    assert not rule.alarms_window(_rw(1, lp_rate=-500.0, lp_mmd=math.log(0.001)))


def test_a_broadcast_alarms_every_recipient_whatever_its_own_evidence():
    rule = AlarmRule.from_config({'evidence': EVIDENCE, 'alarm_tau': -3.0}, pooled_regions=['1'])
    assert rule.alarms_window(_rw(1, lp_rate=-0.1))
    assert rule.alarms_window(_rw(1, n=0))                 # an empty region at this client
    assert not rule.alarms_window(_rw(2, lp_rate=-900.0))
    assert rule.evaluable(_rw(1, lp_rate=-0.1)) and not rule.evaluable(_rw(1, n=0))


def test_an_observational_client_reads_no_broadcast():
    rule = AlarmRule.from_config({'evidence': EVIDENCE, 'feedback': 'observational'}, pooled_regions=['1'])
    assert not rule.alarms_window(_rw(1, lp_rate=-900.0))


def test_an_exception_buys_no_validation_draw_under_version_2():
    c = ClassStatus(cls=3, state='local', exception_open=True, exception_episode='e1')
    assert validation_targets([c], 10, 'routine') == [(3, 'exception')]
    assert validation_targets([c], 10, 'routine', exception_spends=False) == []


# ----------------------------------------------------------------------------- the server
def _server(tmp_path, cfg):
    srv._annotation_cfg = dict(cfg)
    srv._pending_fit_reports = []
    srv._annotation_state_dir = str(tmp_path)
    srv._annotation_counts = {}
    srv._eligible_pending.clear()
    srv._annotation_started = False
    srv._annotation_open = False
    srv._shift_monitor = None


def _decide(cfg, reports):
    metrics, lines, alarm_regions, alarmed, would = {}, [], [], set(), set()
    regions = {k[len('win_n_'):] for m in reports for k in m if k.startswith('win_n_') and k != 'win_n_total'}
    observational = str(cfg.get('feedback', 'intervening')) == 'observational'
    alarm = srv._regional_decisions(cfg, reports, regions, observational, metrics, lines,
                                    alarm_regions, alarmed, would)
    return alarm, metrics, alarmed, would


def test_the_server_scores_each_region_and_alarms_strictly_below_tau():
    reports = [{'cid': 0, 'win_n_1': 100, 'win_flag_1': 3, 'win_lpr_1': math.log(1e-3),
                'win_n_2': 100, 'win_flag_2': 0, 'win_lpr_2': math.log(0.5), 'win_lpm_2': math.log(0.4)},
               {'cid': 1, 'win_n_1': 90, 'win_flag_1': 1, 'win_lpr_1': math.log(0.2)}]
    score_1 = rev.region_score([math.log(1e-3), math.log(0.2)])['score']
    alarm, metrics, alarmed, _ = _decide({'evidence': EVIDENCE, 'alarm_tau': score_1 + 1e-9}, reports)
    assert alarm and alarmed == {'1'}
    assert metrics['ann_score_1'] == pytest.approx(score_1)
    assert metrics['ann_score_min'] == pytest.approx(score_1)
    assert metrics['ann_terms_rate_2'] == 1 and metrics['ann_terms_mmd_2'] == 1
    alarm, _, alarmed, _ = _decide({'evidence': EVIDENCE, 'alarm_tau': score_1}, reports)
    assert not alarm and not alarmed                       # equal is not below


def test_an_observational_producer_records_crossings_and_raises_nothing():
    reports = [{'cid': 0, 'win_n_1': 100, 'win_flag_1': 30, 'win_lpr_1': -200.0}]
    alarm, metrics, alarmed, would = _decide({'evidence': EVIDENCE, 'alarm_tau': -3.0,
                                              'feedback': 'observational'}, reports)
    assert not alarm and not alarmed and would == {'1'} and metrics['ann_would_alarm_1'] == 1
    # a producer without a threshold records its scores only
    alarm, metrics, _, would = _decide({'evidence': EVIDENCE, 'feedback': 'observational'}, reports)
    assert not alarm and not would and 'ann_score_1' in metrics


def test_an_intervening_run_without_a_threshold_is_refused():
    with pytest.raises(ValueError, match='alarm_tau'):
        _decide({'evidence': EVIDENCE}, [{'cid': 0, 'win_n_1': 5, 'win_lpr_1': -1.0}])


def test_a_round_without_evidence_scores_plus_infinity():
    alarm, metrics, _, _ = _decide({'evidence': EVIDENCE, 'alarm_tau': -3.0},
                                   [{'cid': 0, 'win_n_1': 0, 'win_flag_1': 0}])
    assert not alarm and metrics['ann_score_min'] == math.inf and metrics['ann_terms_total'] == 0


# ----------------------------------------------------------------------------- the record
def _fields(scores, alpha=0.05, **over):
    tau, rank = rev.conformal_threshold(scores, alpha)
    k = len(scores)
    f = {'status': 'validated', 'recipe': 'conformal', 'alarm_tau': set_alarm_k.format_score(tau),
         'alpha': repr(alpha), 'rank': str(rank), 'k': str(k),
         'achieved': repr(float(rank) / (k + 1)),
         'seeds': ','.join(str(60 + i) for i in range(k)),
         'runs': ';'.join(f'run{60 + i}' for i in range(k)),
         'stream_scores': ','.join(set_alarm_k.format_score(s) for s in scores)}
    f.update(over)
    return f


SCORES = [-2.1 - 0.05 * i for i in range(19)]


def test_a_conformal_record_reproduces_its_threshold_from_its_scores():
    assert set_alarm_k.conformal_problems(_fields(SCORES)) == []
    assert set_alarm_k.threshold_problems(_fields(SCORES)) == []
    assert set_alarm_k.threshold_problems(_fields(SCORES), regional=True) == []


def test_a_threshold_its_scores_do_not_give_is_refused():
    assert set_alarm_k.conformal_problems(_fields(SCORES, alarm_tau='-2.5'))
    assert set_alarm_k.conformal_problems(_fields(SCORES, rank='2'))
    assert set_alarm_k.conformal_problems(_fields(SCORES, k='20'))
    assert set_alarm_k.conformal_problems(_fields(SCORES, achieved='0.01'))
    nine = dict(_fields(SCORES[:9], alpha=0.10), alpha='0.05')           # 9 runs cannot give 5%
    assert any('cannot support' in p for p in set_alarm_k.conformal_problems(nine))


def test_the_record_counts_have_to_agree():
    assert set_alarm_k.conformal_problems(_fields(SCORES, seeds='60,61'))           # 2 seeds, 19 scores
    assert set_alarm_k.conformal_problems(_fields(SCORES, seeds=','.join(['60'] * 19)))  # repeated
    assert set_alarm_k.conformal_problems(_fields(SCORES, runs='a;b'))


def test_an_undefined_stream_score_is_refused_before_sorting():
    # NaN sorted among numbers could leave -2 at the front, above the true minimum of -1000
    scores = [-2.0, float('nan'), -1000.0] + [-1.0] * 16
    f = _fields([-2.0, -1000.0] + [-1.0] * 17)
    f['stream_scores'] = ','.join(set_alarm_k.format_score(v) for v in scores)
    f['alarm_tau'] = '-2.0'
    assert any('NaN' in p for p in set_alarm_k.conformal_problems(f))


def test_a_plus_infinite_selected_score_gives_no_threshold():
    f = _fields([float('inf')] * 19)
    assert any('finite' in p for p in set_alarm_k.conformal_problems(f))


def test_record_problems_require_the_conformal_fields_and_one_recipe():
    base = dict(_fields(SCORES), base='b', partition='p', clients='10', rounds='57',
                reserved='45', scope='{"a": 1}')
    assert set_alarm_k.record_problems(base) == []
    missing = dict(base); missing.pop('stream_scores')
    assert any('stream_scores' in p for p in set_alarm_k.record_problems(missing))
    mixed = dict(base, alarm_k='3.0')
    assert any('another recipe' in p for p in set_alarm_k.record_problems(mixed))


def test_a_version_1_record_carrying_a_tau_cannot_reach_a_regional_run():
    v1 = {'status': 'validated', 'recipe': 'max+0.5', 'alarm_k': '3.0', 'alarm_k_local': '6.0',
          'alarm_tau': '-1.0'}
    assert set_alarm_k.threshold_problems(v1, regional=True)
    assert any('another recipe' in p for p in set_alarm_k.record_problems(
        dict(v1, base='b', partition='p', clients='10', rounds='57', seeds='42', reserved='45',
             scope='{"a": 1}')))
    assert set_alarm_k.threshold_problems(_fields(SCORES), regional=False)


# ----------------------------------------------------------------------------- boundaries
def test_the_rank_is_exact_at_the_level_boundary():
    assert rev.conformal_rank(19, 0.05) == 1
    assert rev.conformal_rank(19, 0.05 - 1e-12) == 0
    assert rev.conformal_rank(99, 0.29) == 29
    for bad in (0.0, 1.0, float('nan'), float('inf'), -0.1):
        with pytest.raises(ValueError):
            rev.conformal_rank(19, bad)
    # a level just below one selects the largest score and never indexes past it
    assert rev.conformal_threshold(SCORES, 0.99999999999) == (max(SCORES), 19)


def test_the_sidak_adjustment_is_exact_near_one():
    assert rev.log_sidak(-1e-20, 5) == 0.0
    assert rev.log_sidak(math.log(0.5), 2) == pytest.approx(math.log(0.75))
    assert rev.region_score([-1e-20])['score'] <= 0.0
    for bad in (float('inf'), 0.5):
        with pytest.raises(ValueError):
            rev.region_score([bad])


def test_the_supports_are_ordered_and_both_are_needed():
    with pytest.raises(ValueError):
        rev.EvidenceSettings(rate_min_support=60, mmd_min_support=50)
    entry = {'N': 60, 'F': 0, 'M': 60, 'rate_min': 25, 'mmd_min': 50}
    assert fully_supported(entry)
    assert not fully_supported(dict(entry, N=20, M=60))


def test_a_blocked_region_takes_no_acquired_support_in_a_new_version():
    st = settings()
    X, y = data(0)
    idx = np.arange(len(y))
    fit_idx, cal_idx = idx[::2], idx[1::2][:40]            # too few calibration rows for support
    ref = initial_reference(X, y, fit_idx, cal_idx, [0, 1, 2], st)
    ledger = AnnotationLedger('/nonexistent/ledger.json')
    stream = np.arange(len(y))[np.arange(len(y)) % 7 == 0]
    ledger.add(stream, y[stream], 5, 'audit', uses=['cal'] * len(stream))
    args = (ref, weights_for((0, 1, 2)), {0: 0, 1: 1, 2: 2}, X, y, fit_idx, cal_idx, st, 1000,
            np.random.default_rng(1), 4, ledger, initial_revisions([0, 1, 2]))
    free = build_version(1, *args)
    held = build_version(1, *args, blocked=[2])
    assert free.null[2].get('aug_rows') and not held.null[2].get('aug_rows')
    assert held.null[0].get('aug_rows') == free.null[0].get('aug_rows')
