"""Regional drift evidence: finite-sample p-values per client, region and window, and their
combination into one score per region and window.

The monitor divides a client's traffic into regions, the rows the frozen classifier routes to the
same known class, and asks two questions of each region in each window.

Is an unusual share of the region's rows flagged, that is, far from every known-class reference?
The region's held-out calibration rows give `F` flagged among `N`. Under a Jeffreys prior the
region's flag probability has posterior Beta(F + 1/2, N - F + 1/2), and a window's flagged count
`f` among `n` regional rows follows the beta-binomial posterior predictive. The evidence is the
inclusive upper tail Pr(X >= f), which stays finite and small when calibration saw no flags.

Has the region's feature distribution moved? The window's regional rows are compared with held-out
reference rows routed to the region by the maximum mean discrepancy under an RBF kernel, and the
observed discrepancy is ranked among its values over random relabellings of the pooled rows.

Both are returned as natural-log p-values. A region-window combines the p-values of every client
with usable evidence in two fixed ways, Fisher's statistic as its exact chi-square tail and the
smallest p-value adjusted for the number of terms, and takes the smaller. The alarm threshold on
that score is calibrated on whole known-only runs, so neither combination has to be exact.
"""
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import gammaln, logsumexp
from scipy.stats import betabinom

# Why a statistic has no usable evidence in a region-window, in precedence order. `OK` is the
# only reason whose evidence enters the score.
NO_ROWS = 'no_rows'
INVALID_COUNTS = 'invalid_counts'
NO_CALIBRATION = 'no_calibration'
INSUFFICIENT_CALIBRATION = 'insufficient_calibration'
WINDOW_TOO_SMALL = 'window_too_small'
NUMERICAL = 'numerical'
OK = 'ok'
REASONS = (NO_ROWS, INVALID_COUNTS, NO_CALIBRATION, INSUFFICIENT_CALIBRATION, WINDOW_TOO_SMALL,
           NUMERICAL, OK)

# The fixed salt of the calibration split. A row belongs to half B when the lowest bit of its
# mixed index is 1, so the split is a function of the row alone and extends unchanged to any
# calibration labels acquired later.
SPLIT_SALT = 0x5EED_2026_0929
_MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class EvidenceSettings:
    """The supports and resolution the evidence is computed at. They enter the procedure's
    calibration scope, so a record set under one setting is refused under another."""
    rate_min_support: int = 25       # N_min: calibration rows a region needs for rate evidence
    mmd_min_support: int = 50        # M_min: reference rows a region needs for MMD evidence
    mmd_min_window: int = 25         # n_min: window rows a region needs for MMD evidence
    mmd_cap: int = 250               # C: rows drawn from each side for the MMD
    mmd_permutations: int = 999      # R: random relabellings

    def __post_init__(self):
        for name in ('rate_min_support', 'mmd_min_support', 'mmd_min_window', 'mmd_cap',
                     'mmd_permutations'):
            if int(getattr(self, name)) < 1:
                raise ValueError(f'evidence.{name} must be a positive count')
        if self.mmd_min_support < self.rate_min_support:
            # support acquisition stops at the MMD support; below the rate support it would
            # stop while the rate test still had none
            raise ValueError('evidence.mmd_min_support must be at least evidence.rate_min_support')

    @classmethod
    def from_config(cls, acfg: Dict) -> "EvidenceSettings":
        block = dict((acfg or {}).get('evidence', {}) or {})
        return cls(rate_min_support=int(block.get('rate_min_support', cls.rate_min_support)),
                   mmd_min_support=int(block.get('mmd_min_support', cls.mmd_min_support)),
                   mmd_min_window=int(block.get('mmd_min_window', cls.mmd_min_window)),
                   mmd_cap=int(block.get('mmd_cap', cls.mmd_cap)),
                   mmd_permutations=int(block.get('mmd_permutations', cls.mmd_permutations)))

    def as_dict(self) -> Dict[str, int]:
        return {'rate_min_support': self.rate_min_support, 'mmd_min_support': self.mmd_min_support,
                'mmd_min_window': self.mmd_min_window, 'mmd_cap': self.mmd_cap,
                'mmd_permutations': self.mmd_permutations}


# ----------------------------------------------------------------------------- calibration split
def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def in_half_b(rows: Sequence[int], salt: int = SPLIT_SALT) -> np.ndarray:
    """Whether each calibration row belongs to half B, which supplies the regional counts and the
    MMD reference. Half A sets the flag threshold and the kernel bandwidth."""
    rows = np.asarray(rows, dtype=np.int64)
    with np.errstate(over='ignore'):
        mixed = _splitmix64(rows.astype(np.uint64) ^ np.uint64(salt & _MASK64))
    return (mixed & np.uint64(1)).astype(bool)


def split_calibration(rows: Sequence[int], salt: int = SPLIT_SALT) -> Tuple[np.ndarray, np.ndarray]:
    """(half A, half B) of a set of calibration rows, each sorted."""
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    b = in_half_b(rows, salt)
    return rows[~b], rows[b]


# ----------------------------------------------------------------------------- flagged rate
def log_rate_tail(f: int, n: int, F: int, N: int) -> float:
    """log Pr(X >= f) for X ~ BetaBinomial(n, F + 1/2, N - F + 1/2), computed as a log-sum-exp of
    the tail's log probabilities rather than as 1 - cdf, which cancels in the far tail."""
    f, n, F, N = int(f), int(n), int(F), int(N)
    if f <= 0:
        return 0.0
    if f > n:
        return -math.inf
    k = np.arange(f, n + 1)
    return float(min(0.0, logsumexp(betabinom.logpmf(k, n, F + 0.5, N - F + 0.5))))


def rate_evidence(n: int, f: int, N: int, F: int, st: EvidenceSettings) -> Tuple[float, str]:
    """The rate evidence of one region-window and its eligibility reason."""
    if n <= 0:
        return math.nan, NO_ROWS
    if not (0 <= f <= n and 0 <= F <= N):
        return math.nan, INVALID_COUNTS
    if N <= 0:
        return math.nan, NO_CALIBRATION
    if N < st.rate_min_support:
        return math.nan, INSUFFICIENT_CALIBRATION
    lp = log_rate_tail(f, n, F, N)
    if not math.isfinite(lp) or not (lp <= 0.0):
        return math.nan, NUMERICAL
    return lp, OK


# ----------------------------------------------------------------------------- distribution shift
def centred_rbf(Z: np.ndarray, gamma: float) -> np.ndarray:
    """K - 1 for the RBF kernel, as expm1(-gamma d^2), with squared distances from coordinate
    differences. Every permutation weight vector sums to zero, so w'(K - 1)w = w'Kw; the centred
    form keeps small differences between near rows instead of cancelling them against 1, and
    identical rows give exact zeros."""
    d2 = cdist(Z, Z, 'sqeuclidean')
    return np.expm1(-float(gamma) * d2)


def tie_tolerance(n_rows: int, kernel_scale: float) -> float:
    """A bound on the rounding error of w'(K - 1)w over n_rows terms with sum|w| = 2 and
    |K - 1| <= kernel_scale. It is zero when all rows are tied."""
    return 8.0 * int(n_rows) * np.finfo(np.float64).eps * float(kernel_scale)


def mmd_permutation(A: np.ndarray, B: np.ndarray, gamma: float, permutations: int,
                    rng: np.random.Generator) -> Tuple[float, float]:
    """The biased squared MMD between A and B and its permutation log p-value,
    log((1 + #{relabelled >= observed}) / (R + 1)), ties counted as exceedances."""
    A = np.asarray(A, dtype=np.float64); B = np.asarray(B, dtype=np.float64)
    n, m = len(A), len(B)
    Z = np.vstack((A, B)); N = n + m
    K = centred_rbf(Z, gamma)
    R = int(permutations)
    labels = np.zeros((N, R + 1), dtype=bool)
    labels[:n, 0] = True
    for j in range(1, R + 1):
        labels[rng.permutation(N)[:n], j] = True
    W = np.where(labels, 1.0 / n, -1.0 / m)
    stats = np.einsum('ij,ij->j', W, K @ W)
    if not np.all(np.isfinite(stats)):
        # a failed computation is no evidence, never the strongest evidence a count of
        # non-exceedances would make of it
        return math.nan, math.nan
    tol = tie_tolerance(N, float(np.abs(K).max()) if K.size else 0.0)
    exceed = int(np.sum(stats[1:] >= stats[0] - tol))
    return float(stats[0]), float(math.log((1 + exceed) / (R + 1)))


def mmd_evidence(window_rows: np.ndarray, reference_rows: np.ndarray, gamma: float,
                 st: EvidenceSettings, rng: np.random.Generator) -> Tuple[float, float, str]:
    """(MMD^2, log p, reason) for one region-window. At most `mmd_cap` rows are drawn from each
    side without replacement."""
    n, M = len(window_rows), len(reference_rows)
    if n <= 0:
        return math.nan, math.nan, NO_ROWS
    if M <= 0:
        return math.nan, math.nan, NO_CALIBRATION
    if M < st.mmd_min_support:
        return math.nan, math.nan, INSUFFICIENT_CALIBRATION
    if n < st.mmd_min_window:
        return math.nan, math.nan, WINDOW_TOO_SMALL
    A = window_rows[rng.choice(n, size=min(n, st.mmd_cap), replace=False)]
    B = reference_rows[rng.choice(M, size=min(M, st.mmd_cap), replace=False)]
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B)) and math.isfinite(gamma) and gamma > 0):
        return math.nan, math.nan, NUMERICAL
    mmd2, lp = mmd_permutation(A, B, gamma, st.mmd_permutations, rng)
    if not math.isfinite(mmd2) or not math.isfinite(lp) or not (lp <= 0.0):
        return math.nan, math.nan, NUMERICAL
    return mmd2, lp, OK


# ----------------------------------------------------------------------------- combination
def log_chi2_sf_even(x: float, m: int) -> float:
    """log Pr(chi-square with 2m degrees of freedom > x), exact for even degrees of freedom:
    Pr = exp(-x/2) * sum_{j < m} (x/2)^j / j!, summed in logs so that it never underflows."""
    m = int(m)
    if m <= 0:
        raise ValueError('a chi-square tail needs at least one term')
    if x <= 0.0:
        return 0.0
    s = 0.5 * float(x)
    j = np.arange(m)
    return float(min(0.0, -s + logsumexp(j * math.log(s) - gammaln(j + 1))))


def log_sidak(log_p_min: float, m: int) -> float:
    """log(1 - (1 - p)^m) for p = exp(log_p_min): the smallest of m p-values, adjusted.
    1 - (1 - p)^m = -expm1(m log(1 - p)). log(1 - p) is log1p(-p) for small p and
    log(-expm1(log p)) for p near one, where exp(log p) itself would round to one."""
    m = int(m)
    if m <= 0:
        raise ValueError('a Sidak adjustment needs at least one term')
    if math.isnan(log_p_min) or log_p_min > 0.0:
        raise ValueError(f'{log_p_min} is not the log of a probability')
    if log_p_min == 0.0:
        return 0.0
    if log_p_min == -math.inf:
        return -math.inf
    if log_p_min < math.log(1e-12):
        return float(min(0.0, log_p_min + math.log(m)))       # m p to first order
    p = math.exp(log_p_min)
    log_q = math.log1p(-p) if p < 0.5 else math.log(-math.expm1(log_p_min))
    return float(min(0.0, math.log(-math.expm1(m * log_q))))


LOG10 = math.log(10.0)


def region_score(log_ps: Sequence[float]) -> Dict[str, float]:
    """One region-window's score from the log p-values of every client and statistic with usable
    evidence: the pooled branch (Fisher, as its chi-square tail), the single-client branch (the
    smallest p-value, Sidak-adjusted), and their minimum, all as log10 p. An empty set gives no
    score."""
    lps = [float(v) for v in log_ps if v is not None and not math.isnan(float(v))]
    bad = [v for v in lps if v > 0.0]
    if bad:
        # +inf included: no evidence may be larger than certainty, and none is the strongest
        raise ValueError(f'log p-values above zero are not evidence: {bad[:3]}')
    m = len(lps)
    if m == 0:
        return {'m': 0, 'pooled': math.nan, 'local': math.nan, 'score': math.nan}
    if any(math.isinf(v) for v in lps):
        # a p-value of zero in the log domain: the strongest possible evidence in both branches
        return {'m': m, 'pooled': -math.inf, 'local': -math.inf, 'score': -math.inf}
    pooled = log_chi2_sf_even(-2.0 * sum(lps), m) / LOG10
    local = log_sidak(min(lps), m) / LOG10
    return {'m': m, 'pooled': float(pooled), 'local': float(local), 'score': float(min(pooled, local))}


def stream_score(region_window_scores: Sequence[float]) -> float:
    """A run's stream score: the smallest region-window score over its monitored windows. A run
    with no scored region-window has no evidence, and scores +inf so that it can never alarm."""
    vals = [float(v) for v in region_window_scores if v is not None and not math.isnan(float(v))]
    return min(vals) if vals else math.inf


def conformal_rank(k: int, alpha: float) -> int:
    """floor(alpha (k + 1)), with alpha read as the decimal it was written as, so that 0.05 x 20
    is exactly 1 and a level just below it is not promoted by rounding."""
    a = float(alpha)
    if not math.isfinite(a) or not 0.0 < a < 1.0:
        raise ValueError(f'alpha = {alpha} is not a level between 0 and 1')
    if int(k) < 1:
        raise ValueError('a conformal threshold needs at least one calibration run')
    return int(math.floor(Fraction(repr(a)) * (int(k) + 1)))


def conformal_threshold(stream_scores: Sequence[float], alpha: float) -> Tuple[float, int]:
    """The threshold on the region-window score set from k calibration runs' stream scores, and its
    rank: the floor(alpha (k + 1))-th smallest. A new exchangeable run then raises any alarm (a
    region-window score strictly below the threshold) with probability at most alpha. A stream
    score is a number or +inf (a run that scored no region-window); NaN and -inf are refused."""
    s = [float(v) for v in stream_scores]
    if any(math.isnan(v) or v == -math.inf or (math.isfinite(v) and v > 0.0) for v in s):
        # a score is log10 of a value in (0, 1], so it lies in (-inf, 0], or is +inf for a run
        # that scored nothing
        raise ValueError('a stream score is NaN, -inf or above zero, which no complete run records')
    s.sort()
    k = len(s)
    rank = conformal_rank(k, alpha)
    if rank < 1:
        raise ValueError(f'{k} calibration runs cannot support alpha = {alpha}: '
                         f'floor(alpha (k + 1)) = {rank}, and at least 1 is needed')
    if rank > k:
        raise ValueError(f'rank {rank} exceeds the {k} calibration runs')
    return s[rank - 1], rank


def achieved_level(k: int, rank: int) -> float:
    """The marginal bound rank / (k + 1) that a threshold at the given rank guarantees."""
    return float(rank) / float(int(k) + 1)


# ----------------------------------------------------------------------------- in the monitor
# The generator of a region-window's MMD subsamples and relabellings is derived from the run seed,
# the client, the region and the server round alone, so that one region's evidence never depends on
# how many draws another region made, and a replay of the same version reproduces it.
EVIDENCE_STREAM = 0xE71D_2026


def evidence_rng(seed: int, cid: int, region: int, server_round: int) -> np.random.Generator:
    return np.random.default_rng([EVIDENCE_STREAM, int(seed), int(cid), int(region) + 2, int(server_round)])


def reason_code(reason: str) -> int:
    """The reason as a small integer, for a metric that carries numbers only."""
    return REASONS.index(reason)


def regional_calibration(regions: Sequence[int], region_b: np.ndarray, flag_b: np.ndarray,
                         rows_b: np.ndarray, st: EvidenceSettings
                         ) -> Tuple[Dict[int, Dict[str, object]], Dict[int, np.ndarray]]:
    """Each region's calibration from half B of the calibration rows: `N` rows routed to it, `F`
    of them flagged, `M` reference rows for the MMD (the same rows), and whether each statistic
    has the support it needs. Returns the counts and the row indices, per region."""
    region_b = np.asarray(region_b)
    flag_b = np.asarray(flag_b, dtype=bool)
    rows_b = np.asarray(rows_b, dtype=np.int64)
    counts, rows = {}, {}
    for r in regions:
        here = region_b == int(r)
        N = int(here.sum())
        counts[int(r)] = {'N': N, 'F': int((flag_b & here).sum()), 'M': N,
                          'rate_min': int(st.rate_min_support), 'mmd_min': int(st.mmd_min_support)}
        rows[int(r)] = rows_b[here]
    return counts, rows


def effective_support(entry: Dict[str, object]) -> Tuple[int, int, int, bool, bool]:
    """A version-2 region's calibration as it stands: half B's historical rows, plus the
    acquired calibration labels in half B that the version routes there, where the historical
    rows alone do not support both statistics (`aug_rows`, kept with the baselines). Returns
    N, F, M and whether the rate and MMD evidence each have their support."""
    aug = entry.get('aug_rows') or ()
    added = bool(entry.get('provisional')) and len(aug) > 0
    N = int(entry.get('N', 0)) + (int(entry.get('cal_n', 0)) if added else 0)
    F = int(entry.get('F', 0)) + (int(entry.get('cal_flags', 0)) if added else 0)
    M = int(entry.get('M', 0)) + (len(aug) if added else 0)
    return (N, F, M, bool(N >= int(entry.get('rate_min', 1 << 30))),
            bool(M >= int(entry.get('mmd_min', 1 << 30))))
