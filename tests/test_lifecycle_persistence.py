"""
The three measurements a run must persist because nothing can recover them afterwards:
the per-region score
distributions under the version in service and under the shadow, the flagged share of each
known class's held-out samples, and the two flagged shares at a local takeover. Plus the
end-of-round support state, the boundary both recovery figures are measured at.

    python -m pytest tests/test_lifecycle_persistence.py
"""
import json
import os

import numpy as np

from annotation import AnnotationLedger, ReferenceStats, append_scores, scores_path
from annotation import route_numpy
from lifecycle import (SCORE_BIN_EDGES, SCORE_QUANTILES, LifecycleSettings, ShadowComparison,
                       WindowReport, heldout_flagged, monitor_window, recognition_recall,
                       region_key, round_score_distributions, score_distribution,
                       support_state, takeover_comparison)

D = 6


def reference(centre, threshold, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(centre, 1.0, size=(200, D))
    y = np.zeros(200, dtype=np.int64)
    ref = ReferenceStats(0.05).fit(X, y, [0])
    ref.threshold = float(threshold)
    return ref


# ------------------------------------------------- score distributions
def test_the_histogram_bins_in_multiples_of_the_threshold_and_the_threshold_is_an_edge():
    scores = np.array([0.1, 0.6, 1.2, 2.4, 3.0, 9.0, 30.0])
    regions = np.zeros(len(scores), dtype=np.int64)
    out = score_distribution(scores, regions, threshold=2.0)['0']
    # edges are (0, .25, .5, .75, 1, 1.25, 1.5, 2, 3, 5) times the threshold, then open above
    assert len(out['hist']) == len(SCORE_BIN_EDGES)
    assert sum(out['hist']) == len(scores)
    # the threshold sits on the edge at index 4, so the flagged count is the tail from there
    assert sum(out['hist'][4:]) == out['flagged'] == int((scores >= 2.0).sum())


def test_the_distribution_is_kept_per_region_and_skips_regions_with_no_events():
    scores = np.array([0.5, 1.5, 2.5, 3.5])
    regions = np.array([1, 1, -1, -1])
    out = score_distribution(scores, regions, threshold=2.0, regions=[1, -1, 4])
    assert sorted(out) == ['1', 'other']
    assert out['1']['n'] == 2 and out['other']['n'] == 2
    assert out['other']['flagged'] == 2 and out['1']['flagged'] == 0


def test_the_quantiles_are_of_the_raw_scores_so_two_thresholds_can_be_drawn_together():
    scores = np.arange(1, 101, dtype=float)
    out = score_distribution(scores, np.zeros(100, dtype=np.int64), threshold=50.0)['0']
    assert np.allclose(out['q'], np.quantile(scores, SCORE_QUANTILES))
    assert out['threshold'] == 50.0


def window(threshold, scores, regions):
    return WindowReport(scores=np.asarray(scores), flagged=np.asarray(scores) >= threshold,
                        region_win=np.asarray(regions), regions=[], cov_rate=1.0, cov_mmd=1.0,
                        cov_prov=0.0)


def test_a_round_keeps_the_same_window_under_the_version_in_service_and_under_the_shadow():
    live = window(2.0, [0.5, 3.0], [1, 1])
    shadow_report = window(1.0, [4.0, 9.0], [1, 1])
    shadow = ShadowComparison(version=2, shadow=1, flagged=2, n=2, threshold=1.0,
                              report=shadow_report)
    entry = round_score_distributions(live, 2.0, shadow, version=2)
    assert entry['version'] == 2 and entry['shadow_version'] == 1
    assert entry['live']['1']['flagged'] == 1 and entry['shadow']['1']['flagged'] == 2
    assert entry['shadow']['1']['threshold'] == 1.0


def test_without_a_shadow_the_round_keeps_only_the_version_in_service():
    entry = round_score_distributions(window(2.0, [0.5], [1]), 2.0, None, version=0)
    assert 'shadow' not in entry and entry['live']['1']['n'] == 1


def test_a_round_already_written_keeps_what_it_wrote(tmp_path):
    append_scores(str(tmp_path), 0, 5, {'version': 1, 'live': {}})
    append_scores(str(tmp_path), 0, 5, {'version': 99, 'live': {}})
    append_scores(str(tmp_path), 0, 6, {'version': 2, 'live': {}})
    out = json.load(open(scores_path(str(tmp_path), 0)))
    assert out['5']['version'] == 1 and out['6']['version'] == 2


# ------------------------------------------------- held-out familiarity
class FakeVersion:
    def __init__(self, ref):
        self.ref = ref


def test_the_held_out_flagged_share_is_reported_with_its_count_beside_the_recall():
    rng = np.random.default_rng(1)
    feats = np.concatenate([rng.normal(0.0, 0.5, size=(100, D)),
                            rng.normal(20.0, 0.5, size=(50, D))]).astype(np.float64)
    y = np.concatenate([np.zeros(100, np.int64), np.full(50, 4, np.int64)])
    ref = ReferenceStats(0.05).fit(feats[:100], y[:100], [0])
    ref.calibrate(feats[:100], 0.02)
    out = heldout_flagged(FakeVersion(ref), feats, y, {4: np.arange(100, 150)},
                          np.arange(0, 100), known=[0, 4], initial_classes=[0])
    assert out[4][0] == 1.0 and out[4][1] == 50          # far away: every held-out sample flagged
    assert out[0][1] == 100 and out[0][0] <= 0.05        # the client's own normal traffic


def test_a_class_the_client_does_not_know_is_not_measured():
    rng = np.random.default_rng(2)
    feats = rng.normal(0.0, 0.5, size=(60, D))
    y = np.zeros(60, np.int64)
    ref = ReferenceStats(0.05).fit(feats, y, [0])
    ref.threshold = 100.0
    out = heldout_flagged(FakeVersion(ref), feats, y, {7: np.arange(0, 10)},
                          np.empty(0, np.int64), known=[0], initial_classes=[0])
    assert out == {}


def _weights(neurons, features=D):
    """The six arrays `route_numpy` reads, shaped like model.py's head."""
    rng = np.random.default_rng(7)
    return [rng.normal(size=(features, 8)).astype(np.float32), np.zeros(8, np.float32),
            rng.normal(size=(8, 8)).astype(np.float32), np.zeros(8, np.float32),
            rng.normal(size=(8, neurons)).astype(np.float32), np.zeros(neurons, np.float32)]


def test_a_class_the_client_holds_no_row_of_has_no_recall_rather_than_an_error():
    """An ownership family that removes a class from a client leaves that class an empty
    held-out population, and the round after the class is confirmed still completes.

    The recall is absent, not zero and not NaN: the client measured nothing, and a zero
    here would be read as a client that recognises none of the class."""
    rng = np.random.default_rng(11)
    feats = rng.normal(size=(40, D)).astype(np.float32)
    y = np.concatenate([np.zeros(30, np.int64), np.full(10, 4, np.int64)])
    weights = _weights(neurons=3)
    class_of_neuron = {0: 0, 1: 4, 2: 2}
    out = recognition_recall(weights, feats, y, class_of_neuron,
                             heldout={4: np.arange(30, 40), 2: np.empty(0, np.int64)},
                             val_idx=np.arange(0, 30), known=[0, 4, 2], initial_classes=[0])
    assert 2 not in out, out
    assert 4 in out and 0.0 <= out[4] <= 1.0, out
    assert 0 in out, out


def test_routing_an_empty_population_gives_an_empty_answer():
    """Several callers pass a selection that can be empty, and routing it returns an empty
    int64 array rather than raising."""
    out = route_numpy(_weights(neurons=3), np.empty((0, D), np.float32), {0: 0, 1: 4, 2: 2})
    assert out.shape == (0,) and out.dtype == np.int64


# ------------------------------------------------- the cost of sharing at a site
def test_the_takeover_compares_both_references_on_the_same_local_validation_labels(tmp_path):
    rng = np.random.default_rng(3)
    feats = np.concatenate([rng.normal(0.0, 0.5, size=(100, D)),
                            rng.normal(9.0, 0.5, size=(40, D))]).astype(np.float64)
    y = np.concatenate([np.zeros(100, np.int64), np.full(40, 4, np.int64)])
    ledger = AnnotationLedger(str(tmp_path / 'ledger.json'))
    ledger.add(np.arange(100, 140), y[100:140], 6, 'regioncal', ['val'] * 40)
    shared = ReferenceStats(0.05).fit(feats[:100], y[:100], [0])      # holds no class 4 mode
    shared.threshold = 5.0
    local = ReferenceStats(0.05).fit(feats[:100], y[:100], [0])
    local.add_class(feats[100:140], y[100:140], 4, 0.5)               # built from this site's own
    local.threshold = 5.0
    out = takeover_comparison(4, shared, local, feats, ledger)
    assert out['n'] == 40 and out['cls'] == 4
    assert out['shared'] == 1.0 and out['local'] < out['shared']


def test_a_client_with_no_validation_labels_of_the_class_has_nothing_to_compare(tmp_path):
    ledger = AnnotationLedger(str(tmp_path / 'ledger.json'))
    ref = reference(0.0, 1.0)
    assert takeover_comparison(4, ref, ref, np.zeros((5, D)), ledger) is None


# ------------------------------------------------- the end-of-round boundary
class NullVersion:
    def __init__(self, null):
        self.null = null


def test_support_follows_a_rate_null_or_a_provisional_baseline_at_the_target():
    version = NullVersion({
        1: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002},                       # a rate null
        2: {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
            'provisional': True, 'cal_n': 60, 'cal_flags': 1},                 # supported
        3: {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
            'provisional': True, 'cal_n': 20, 'cal_flags': 1},                 # short of it
        4: {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan')},         # nothing
    })
    out = support_state(version, region_cal_target=50)
    assert out[1]['supported'] and out[1]['rate_null'] and not out[1]['provisional']
    assert out[2]['supported'] and out[2]['cal_n'] == 60
    assert not out[3]['supported'] and out[3]['provisional']
    assert not out[4]['supported']


def test_a_client_with_no_version_yet_reports_no_support():
    assert support_state(None, 50) == {}


def test_the_region_name_matches_the_one_the_metrics_use():
    assert region_key(-1) == 'other' and region_key(4) == '4'
