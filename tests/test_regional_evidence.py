"""The regional evidence of procedure version 2, checked against independent calculations."""
import math

import mpmath as mp
import numpy as np
import pytest
from scipy.stats import chi2

import regional_evidence as re_

mp.mp.dps = 60


def exact_log_tail(f, n, F, N):
    """log Pr(X >= f) for the beta-binomial, by high-precision summation of its pmf."""
    a, b = mp.mpf(F) + mp.mpf('0.5'), mp.mpf(N - F) + mp.mpf('0.5')
    lb = lambda x, y: mp.log(mp.beta(x, y))
    terms = [mp.exp(mp.log(mp.binomial(n, k)) + lb(k + a, n - k + b) - lb(a, b)) for k in range(f, n + 1)]
    return float(mp.log(mp.fsum(terms)))


@pytest.mark.parametrize('f,n,F,N', [(20, 100, 0, 1000), (100, 100, 0, 100), (2, 114, 0, 269),
                                     (1, 25, 0, 61), (1, 1, 0, 20000), (3, 150, 20, 2000), (1, 25, 0, 30)])
def test_the_rate_tail_matches_a_high_precision_summation(f, n, F, N):
    assert re_.log_rate_tail(f, n, F, N) == pytest.approx(exact_log_tail(f, n, F, N), abs=1e-9)


def test_the_rate_tail_has_exact_edges():
    assert re_.log_rate_tail(0, 50, 3, 500) == 0.0
    assert re_.log_rate_tail(51, 50, 3, 500) == -math.inf


def test_a_far_tail_that_one_minus_the_cdf_loses_is_kept():
    # SciPy's betabinom.sf is 1 - cdf and returns 0 here; the true log tail is about -51.86
    assert re_.log_rate_tail(20, 100, 0, 1000) == pytest.approx(-51.861222, abs=1e-5)


def test_rate_evidence_reasons_follow_their_precedence():
    st = re_.EvidenceSettings()
    assert re_.rate_evidence(0, 0, 100, 1, st)[1] == re_.NO_ROWS
    assert re_.rate_evidence(10, 11, 100, 1, st)[1] == re_.INVALID_COUNTS
    assert re_.rate_evidence(10, 1, 0, 0, st)[1] == re_.NO_CALIBRATION
    assert re_.rate_evidence(10, 1, 24, 0, st)[1] == re_.INSUFFICIENT_CALIBRATION
    lp, reason = re_.rate_evidence(10, 1, 25, 0, st)
    assert reason == re_.OK and lp < 0


def _perm_p(A, B, seed):
    return math.exp(re_.mmd_permutation(A, B, 1.0, 199, np.random.default_rng(seed))[1])


@pytest.mark.parametrize('n,m', [(250, 250), (50, 100), (100, 50), (1, 1)])
def test_all_tied_samples_give_p_one(n, m):
    assert [_perm_p(np.ones((n, 2)), np.ones((m, 2)), s) for s in (0, 1, 2)] == pytest.approx([1.0] * 3)


def test_a_reordered_identical_multiset_gives_p_one():
    A = np.repeat([[0.0, 0.0], [1.0, 1.0]], 125, axis=0)
    assert [_perm_p(A, A[::-1].copy(), s) for s in (0, 1, 2)] == pytest.approx([1.0] * 3)


@pytest.mark.parametrize('shift', [(0.0, 0.0), (1.0, 1.0), (100.0, -50.0)])
@pytest.mark.parametrize('delta', [1e-5, 1e-7, 1e-9])
def test_genuine_near_ties_resolve_wherever_the_samples_lie(shift, delta):
    for n, m in ((250, 250), (50, 100)):
        A = np.zeros((n, 2)) + shift
        B = np.zeros((m, 2)) + shift
        B[:, 0] += delta
        assert [_perm_p(A, B, s) for s in (0, 1, 2)] == pytest.approx([0.005] * 3)


def test_the_centred_statistic_equals_the_ordinary_mmd():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(60, 7)); B = rng.normal(0.3, 1, size=(40, 7)); g = 0.05
    def k(X, Y):
        return np.exp(-g * ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
    ordinary = k(A, A).mean() + k(B, B).mean() - 2 * k(A, B).mean()
    assert re_.mmd_permutation(A, B, g, 19, rng)[0] == pytest.approx(ordinary, abs=1e-14)


def test_exchangeable_samples_give_nominal_p_values():
    rng = np.random.default_rng(5)
    ps = np.array([math.exp(re_.mmd_permutation(rng.normal(size=(60, 4)), rng.normal(size=(80, 4)),
                                                0.1, 199, rng)[1]) for _ in range(300)])
    assert 0.02 <= float(np.mean(ps <= 0.05)) <= 0.09
    assert float(np.mean(ps <= 0.01)) <= 0.03


def test_mmd_evidence_reasons_follow_their_precedence():
    st = re_.EvidenceSettings()
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(60, 3))
    assert re_.mmd_evidence(np.zeros((0, 3)), ref, 0.1, st, rng)[2] == re_.NO_ROWS
    assert re_.mmd_evidence(rng.normal(size=(30, 3)), np.zeros((0, 3)), 0.1, st, rng)[2] == re_.NO_CALIBRATION
    assert re_.mmd_evidence(rng.normal(size=(30, 3)), ref[:49], 0.1, st, rng)[2] == re_.INSUFFICIENT_CALIBRATION
    assert re_.mmd_evidence(rng.normal(size=(24, 3)), ref, 0.1, st, rng)[2] == re_.WINDOW_TOO_SMALL
    assert re_.mmd_evidence(rng.normal(size=(30, 3)), ref, 0.1, st, rng)[2] == re_.OK


@pytest.mark.parametrize('x,m', [(3.0, 1), (40.0, 5), (200.0, 20), (2000.0, 1), (2000.0, 20)])
def test_the_even_chi_square_tail_matches_a_high_precision_value(x, m):
    exact = float(mp.log(mp.gammainc(m, mp.mpf(x) / 2, mp.inf, regularized=True)))
    assert re_.log_chi2_sf_even(x, m) == pytest.approx(exact, abs=1e-9)


def test_the_chi_square_tail_survives_where_scipy_underflows():
    assert chi2.logsf(4000.0, 2) == -math.inf or chi2.logsf(4000.0, 2) < -1000
    assert re_.log_chi2_sf_even(4000.0, 1) == pytest.approx(-2000.0)


def test_the_sidak_adjustment_has_exact_edges():
    assert re_.log_sidak(0.0, 20) == 0.0
    assert re_.log_sidak(math.log(0.01), 1) == pytest.approx(math.log(0.01))
    assert re_.log_sidak(math.log(0.01), 20) == pytest.approx(math.log(1 - 0.99 ** 20))
    assert re_.log_sidak(-40.0, 10) == pytest.approx(-40.0 + math.log(10), rel=1e-9)


def test_a_region_score_takes_the_smaller_branch_and_ignores_missing_terms():
    one_strong = [math.log(1e-8)] + [math.log(0.5)] * 9
    s = re_.region_score(one_strong + [math.nan, None])
    assert s['m'] == 10 and s['score'] == min(s['pooled'], s['local'])
    assert s['local'] < s['pooled']                         # one strong client: the local branch
    s = re_.region_score([math.log(0.02)] * 10)
    assert s['pooled'] < s['local']                         # a weak shared signal: the pooled branch
    assert math.isnan(re_.region_score([])['score'])
    assert re_.region_score([-math.inf, math.log(0.5)])['score'] == -math.inf


def test_the_calibration_split_is_deterministic_and_balanced():
    rows = np.arange(100_000)
    b = re_.in_half_b(rows)
    assert np.array_equal(b, re_.in_half_b(rows))
    assert 0.49 < b.mean() < 0.51
    A, B = re_.split_calibration(rows[::-1])
    assert len(A) + len(B) == len(rows) and not np.intersect1d(A, B).size
    # a row's half does not depend on the set it arrives in
    assert np.array_equal(re_.in_half_b(rows[5000:6000]), b[5000:6000])


@pytest.mark.parametrize('k,alpha,rank', [(19, 0.05, 1), (9, 0.10, 1), (39, 0.05, 2), (3, 0.25, 1)])
def test_the_conformal_threshold_takes_the_declared_rank(k, alpha, rank):
    scores = list(np.linspace(-5.0, -1.0, k))[::-1]
    tau, r = re_.conformal_threshold(scores, alpha)
    assert r == rank and tau == sorted(scores)[rank - 1]
    assert re_.achieved_level(k, r) <= alpha + 1e-12


def test_too_few_calibration_runs_for_the_level_are_refused():
    with pytest.raises(ValueError, match='cannot support'):
        re_.conformal_threshold([-2.0] * 18, 0.05)


def test_a_run_with_no_scored_region_window_can_never_alarm():
    assert re_.stream_score([math.nan, None]) == math.inf
