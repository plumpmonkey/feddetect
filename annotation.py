"""
Label availability, novelty scoring, the annotation backlog, detector versions and
window statistics for the discovery lifecycle.

The rule this module enforces: training may use historical labels and labels returned
through annotation. Nothing else. A client holds

  historical   samples of the classes known at the start, all labelled, less the
               stream fraction
  stream       the same fraction of every class, initial and injected, cut into one
               disjoint window per round; an injected class's windows run from its
               arrival round to the end. Each event is scored once, on arrival,
               before any label is revealed, and is never presented again as traffic
  backlog      flagged stream events awaiting investigation; annotated events leave
               it, unresolved ones stay across rounds and across confirmations
  annotated    events whose label an analyst has revealed, with the round, the
               budget allocation that paid for it (candidate, learning, audit) and
               the use assigned at reveal: 'train' (classifier only; candidate
               labels), 'fit' (classifier and detector reference) or 'val' (detector
               validation only). Uses are never reshuffled.
  held-out     the non-stream part of an injected class. Never trained on; its labels
               are read only to score recognition of a class once it is known

and trains on historical plus annotated samples of classes the model knows.

Detector version: reference means and one shrunk covariance on the raw features, a
threshold at the (1 - fpr) quantile of a designated labelled calibration set, a
frozen routing model, and per predicted-class region a null distribution of the
flagged rate and the within-region MMD from bootstrap windows of the calibration set
with mixture variation. A version stays in service until a candidate containing a
newly confirmed class passes three checks: known-traffic false alarms at target,
the confirmed class not flagged at an alarming rate on held-out annotated
samples, and retained sensitivity on backlog candidates the annotations did not
attribute to the confirmed class.

All state is persisted per client under the run directory because Flower's
simulation re-creates the client object every round.
"""

import copy
import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------- scoring
class ReferenceStats:
    """Per-class means and a tied, shrinkage-regularised precision matrix."""

    def __init__(self, shrink: float = 0.05):
        self.shrink = shrink
        self.classes: List[int] = []
        self.means: Dict[int, np.ndarray] = {}
        self.precision: Optional[np.ndarray] = None
        self.class_precision: Dict[int, np.ndarray] = {}   # classes with their own covariance
        self.threshold: Optional[float] = None

    def fit(self, X: np.ndarray, y: np.ndarray, classes: List[int]) -> "ReferenceStats":
        X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        self.classes = [int(c) for c in classes if np.any(y == c)]
        self.means = {c: X[y == c].mean(0) for c in self.classes}
        centred = np.concatenate([X[y == c] - self.means[c] for c in self.classes])
        cov = np.cov(centred, rowvar=False)
        d = cov.shape[0]
        cov = (1 - self.shrink) * cov + self.shrink * (np.trace(cov) / d) * np.eye(d)
        self.precision = np.linalg.inv(cov)
        return self

    def add_class(self, X: np.ndarray, y: np.ndarray, c: int, lam: float = 0.5) -> "ReferenceStats":
        """
        Add a confirmed class from representative labelled samples, with its own
        covariance shrunk toward the tied one: (1 - lam) * tied + lam * own. The
        samples must not be the top of a score ranking; a mean fitted from those does
        not cover the class.
        """
        X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        Xc = X[y == c]
        if len(Xc) == 0:
            return self
        c = int(c)
        self.means[c] = Xc.mean(0)
        if c not in self.classes:
            self.classes.append(c)
        tied = np.linalg.inv(self.precision)
        own = np.cov(Xc - self.means[c], rowvar=False) if len(Xc) > 1 else tied
        d = tied.shape[0]
        own = (1 - self.shrink) * own + self.shrink * (np.trace(own) / d) * np.eye(d)
        self.class_precision[c] = np.linalg.inv((1 - lam) * tied + lam * own)
        return self

    @staticmethod
    def moments(X: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        """
        The sufficient statistics of a set of samples: the
        count, the sum of the feature values and the sum of their outer products. They are
        sums, so statistics from different sites add, which is what lets the server pool
        them without seeing a sample.
        """
        X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        return int(len(X)), X.sum(0), X.T @ X

    @staticmethod
    def from_moments(n: int, total: np.ndarray, second: np.ndarray,
                     shrink: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        The mean and the covariance those statistics imply, shrunk exactly as `add_class`
        shrinks a class's own covariance: (1 - shrink) * cov + shrink * trace / d * I.

        The covariance is the sample covariance, the scatter about the mean divided by
        n - 1, which is the estimator `add_class` gets from `np.cov` and not the
        population form the sufficient statistics give directly. A pooled reference and a
        locally fitted one are compared against the same threshold and mixed in the same
        (1 - lambda) * tied + lambda * own blend, so they must be the same estimator; at
        the batch minimum of 30 the two differ by about 3%.
        """
        n = int(n)
        total = np.asarray(total, dtype=np.float64).reshape(-1)
        second = np.asarray(second, dtype=np.float64)
        mean = total / max(n, 1)
        scatter = second - n * np.outer(mean, mean)
        cov = scatter / max(n - 1, 1)
        d = cov.shape[0]
        cov = (1 - shrink) * cov + shrink * (np.trace(cov) / d) * np.eye(d)
        return mean, cov

    def add_shared_class(self, mean: np.ndarray, cov: np.ndarray, c: int,
                         lam: float = 0.5) -> "ReferenceStats":
        """
        Add a class from a reference published by the federation: the shared mean, this
        client's own tied covariance, and a class covariance (1 - lam) * tied + lam *
        shared. The shared covariance arrives already shrunk by the server's pooling, so
        it is not shrunk again here. No threshold is shared: the
        caller calibrates on its own data, because a threshold belongs to the site whose
        traffic set it.
        """
        c = int(c)
        self.means[c] = np.asarray(mean, dtype=np.float64).reshape(-1)
        if c not in self.classes:
            self.classes.append(c)
        tied = np.linalg.inv(self.precision)
        shared = np.asarray(cov, dtype=np.float64)
        self.class_precision[c] = np.linalg.inv((1 - lam) * tied + lam * shared)
        return self

    def copy_class_from(self, other: "ReferenceStats", c: int) -> "ReferenceStats":
        """Take one class's reference from another version, unchanged. Used when a rollback
        rebuilds a version from the references its snapshots hold."""
        c = int(c)
        if c not in other.means:
            return self
        self.means[c] = np.array(other.means[c], dtype=np.float64)
        if c not in self.classes:
            self.classes.append(c)
        if c in other.class_precision:
            self.class_precision[c] = np.array(other.class_precision[c], dtype=np.float64)
        else:
            self.class_precision.pop(c, None)
        return self

    def drop_class(self, c: int) -> "ReferenceStats":
        c = int(c)
        self.means.pop(c, None)
        self.class_precision.pop(c, None)
        self.classes = [k for k in self.classes if int(k) != c]
        return self

    def distances(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        return np.stack([np.einsum("ij,jk,ik->i", X - self.means[c], self.class_precision.get(c, self.precision), X - self.means[c])
                         for c in self.classes], axis=1)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Minimum class-conditional distance. Higher means less like any known class."""
        return self.distances(X).min(1)

    def nearest(self, X: np.ndarray) -> np.ndarray:
        """Class of the nearest reference mean. Observable, label-free."""
        cls = np.array(self.classes)
        return cls[self.distances(X).argmin(1)]

    def calibrate(self, X_heldout: np.ndarray, fpr: float) -> float:
        self.threshold = float(np.quantile(self.score(X_heldout), 1.0 - fpr))
        return self.threshold


# ----------------------------------------------------------------------------- ledger
class AnnotationLedger:
    """
    Which stream events of one client have had their label revealed, when, and why.

    Each entry carries an immutable selection record: the purpose the label was drawn
    for, the trigger that selected it, the use it was assigned at reveal, the target
    class where one was known, and the episode it serves. `role` is the coarse budget
    allocation, which `eligible_audit_mask` reads: 'audit' is uniform over the whole window and valid under any routing, 'regioncal'
    covers every draw that is uniform only within a region of one routing model, and
    'learning' and 'candidate' select by score or prediction. `purpose` is the finer name
    the analyst-effort accounting reads.
    """

    #  index -> (label, round, role, use, version drawn under, region drawn from,
    #            purpose, trigger, target class, episode). Version and region are -1
    #            unless the draw was regional;
    #            target is -1 where no class was targeted and episode '' where none.
    def __init__(self, path: str):
        self.path = path
        self.entries: Dict[int, Tuple[int, int, str, str, int, int, str, str, int, str]] = {}
        if os.path.isfile(path):
            with open(path) as fh:
                raw = json.load(fh)
            for k, v in raw.items():
                role = str(v[2]) if len(v) > 2 else 'candidate'
                self.entries[int(k)] = (int(v[0]), int(v[1]), role,
                                        str(v[3]) if len(v) > 3 else 'train',
                                        int(v[4]) if len(v) > 4 else -1, int(v[5]) if len(v) > 5 else -1,
                                        str(v[6]) if len(v) > 6 else role,
                                        str(v[7]) if len(v) > 7 else 'routine',
                                        int(v[8]) if len(v) > 8 else -1,
                                        str(v[9]) if len(v) > 9 else '')

    def indices(self) -> np.ndarray:
        return np.fromiter(self.entries.keys(), dtype=np.int64, count=len(self.entries))

    def labels(self) -> np.ndarray:
        return np.fromiter((v[0] for v in self.entries.values()), dtype=np.int64, count=len(self.entries))

    def roles(self) -> np.ndarray:
        return np.array([v[2] for v in self.entries.values()], dtype=object)

    def rounds(self) -> np.ndarray:
        return np.fromiter((v[1] for v in self.entries.values()), dtype=np.int64, count=len(self.entries))

    def uses(self) -> np.ndarray:
        return np.array([v[3] for v in self.entries.values()], dtype=object)

    def versions(self) -> np.ndarray:
        return np.fromiter((v[4] for v in self.entries.values()), dtype=np.int64, count=len(self.entries))

    def regions(self) -> np.ndarray:
        return np.fromiter((v[5] for v in self.entries.values()), dtype=np.int64, count=len(self.entries))

    def purposes(self) -> np.ndarray:
        return np.array([v[6] for v in self.entries.values()], dtype=object)

    def triggers(self) -> np.ndarray:
        return np.array([v[7] for v in self.entries.values()], dtype=object)

    def targets(self) -> np.ndarray:
        return np.fromiter((v[8] for v in self.entries.values()), dtype=np.int64, count=len(self.entries))

    def episodes(self) -> np.ndarray:
        return np.array([v[9] for v in self.entries.values()], dtype=object)

    def add(self, indices: np.ndarray, labels: np.ndarray, server_round: int, role: str,
            uses: Optional[np.ndarray] = None, version: int = -1, regions: Optional[np.ndarray] = None,
            purpose: Optional[str] = None, trigger: str = 'routine', target=None,
            episode: str = '') -> Dict[int, int]:
        """
        Record revealed labels with their use and, for regional draws, the detector
        version and region they were drawn under, together with the selection record.
        Returns the count of new labels per class. An index already in the
        ledger keeps the record it was drawn under; a label is never reselected and its
        record is never rewritten.
        """
        counts: Dict[int, int] = {}
        idx = np.asarray(indices).tolist()
        if uses is None:
            uses = ['train'] * len(idx)
        regs = [-1] * len(idx) if regions is None else np.asarray(regions).tolist()
        purpose = role if purpose is None else str(purpose)
        # `target` is one class for the whole draw, or one per event where the draw picked
        # each event for a different class, as the learning draw does from the classifier's
        # prediction. It is recorded at selection and never read from the label.
        if target is None:
            tgts = [-1] * len(idx)
        elif np.ndim(target) == 0:
            tgts = [int(target)] * len(idx)
        else:
            tgts = [int(t) for t in np.asarray(target).tolist()]
        for i, lab, use, reg, tgt in zip(idx, np.asarray(labels).tolist(), list(uses), regs, tgts):
            if i not in self.entries:
                self.entries[i] = (int(lab), int(server_round), role, str(use), int(version), int(reg),
                                   purpose, str(trigger), int(tgt), str(episode))
                counts[int(lab)] = counts.get(int(lab), 0) + 1
        return counts

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({str(k): list(v) for k, v in self.entries.items()}, fh)
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------- backlog
class Backlog:
    """Flagged stream events awaiting investigation: index -> (score, round, region)."""

    def __init__(self, path: str):
        self.path = path
        self.entries: Dict[int, Tuple[float, int, int]] = {}
        if os.path.isfile(path):
            with open(path) as fh:
                raw = json.load(fh)
            self.entries = {int(k): (float(v[0]), int(v[1]), int(v[2])) for k, v in raw.items()}

    def add(self, indices: np.ndarray, scores: np.ndarray, server_round: int, regions: np.ndarray) -> None:
        for i, s, r in zip(np.asarray(indices).tolist(), np.asarray(scores).tolist(), np.asarray(regions).tolist()):
            if i not in self.entries:
                self.entries[i] = (float(s), int(server_round), int(r))

    def remove(self, indices) -> None:
        for i in np.asarray(indices).tolist():
            self.entries.pop(int(i), None)

    def resolve(self, indices: np.ndarray, new_scores: np.ndarray, server_round: int, version: int, path: str) -> int:
        """
        Move entries out of the active queue into a resolved store on disk (append), so a
        detector update changes their priority without erasing the evidence. Returns the
        number moved.
        """
        rows = []
        for i, ns in zip(np.asarray(indices).tolist(), np.asarray(new_scores).tolist()):
            e = self.entries.pop(int(i), None)
            if e is not None:
                rows.append([int(i), e[0], ns, e[1], e[2], int(server_round), int(version)])
        if rows:
            prev = json.load(open(path)) if os.path.isfile(path) else []
            tmp = path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(prev + rows, fh)     # [index, old score, new score, round flagged, region, round resolved, version]
            os.replace(tmp, path)
        return len(rows)

    def indices(self) -> np.ndarray:
        return np.fromiter(self.entries.keys(), dtype=np.int64, count=len(self.entries))

    def scores(self) -> np.ndarray:
        return np.fromiter((v[0] for v in self.entries.values()), dtype=np.float64, count=len(self.entries))

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({str(k): [v[0], v[1], v[2]] for k, v in self.entries.items()}, fh)
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------- queue
def select_for_annotation(scores: np.ndarray, budget: int, rng: np.random.Generator,
                          pool_factor: int = 3) -> np.ndarray:
    """
    Positions (into `scores`) to hand to the analyst. Take the top pool_factor * budget
    by score, then draw `budget` of them uniformly, so one dense cluster does not take
    every slot.
    """
    n = len(scores)
    if n == 0 or budget <= 0:
        return np.empty(0, dtype=np.int64)
    budget = min(budget, n)
    pool = min(n, pool_factor * budget)
    top = np.argpartition(-scores, pool - 1)[:pool] if pool < n else np.arange(n)
    return rng.choice(top, size=budget, replace=False)


def split_budget(budget: int, split: Dict[str, float]) -> Dict[str, int]:
    """
    Integer allocations that sum to the budget, largest remainder. Nothing in the
    simulation calls it.
    """
    keys = ['candidates', 'learning', 'audit', 'regioncal']
    w = np.array([max(0.0, float(split.get(k, 0.0))) for k in keys])
    if w.sum() <= 0:
        w = np.array([1.0, 0.0, 0.0, 0.0])
    raw = budget * w / w.sum()
    alloc = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - alloc))[: int(budget - alloc.sum())]:
        alloc[i] += 1
    return dict(zip(keys, alloc.tolist()))


# ----------------------------------------------------------------------------- MMD
def rbf_mmd2(A: np.ndarray, B: np.ndarray, gamma: float) -> float:
    def k(X, Y):
        XX = (X * X).sum(1)[:, None]; YY = (Y * Y).sum(1)[None, :]
        return np.exp(-gamma * (XX + YY - 2 * X @ Y.T))
    return float(k(A, A).mean() + k(B, B).mean() - 2 * k(A, B).mean())


def median_gamma(F: np.ndarray, rng: np.random.Generator, n: int = 1500) -> float:
    S = F[rng.choice(len(F), size=min(n, len(F)), replace=False)].astype(np.float64)
    sq = (S * S).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * S @ S.T
    med = np.median(d2[d2 > 1e-9])
    return 1.0 / med if med > 0 else 1.0


def region_statistics(X_ref: np.ndarray, region_ref: np.ndarray,
                      X_arr: np.ndarray, region_arr: np.ndarray, flagged_arr: np.ndarray,
                      regions: List[int], gamma: float, rng: np.random.Generator,
                      n_mmd: int = 2500, min_region: int = 50) -> Dict[int, Dict[str, float]]:
    """
    Per region: arriving count, flagged count, and MMD between reference and arriving
    traffic the model routes to that region. Regions with fewer than `min_region`
    samples on either side report MMD as NaN.
    """
    out = {}
    for r in regions:
        m_arr = region_arr == r
        m_ref = region_ref == r
        n = int(m_arr.sum())
        stat = {"n": n, "flagged": int(flagged_arr[m_arr].sum()) if n else 0, "mmd": float("nan")}
        if n >= min_region and m_ref.sum() >= min_region:
            A = X_ref[m_ref]; B = X_arr[m_arr]
            A = A[rng.choice(len(A), size=min(n_mmd, len(A)), replace=False)]
            B = B[rng.choice(len(B), size=min(n_mmd, len(B)), replace=False)]
            stat["mmd"] = rbf_mmd2(A.astype(np.float64), B.astype(np.float64), gamma)
        out[r] = stat
    return out


# ----------------------------------------------------------------------------- stream
def _largest_remainder(props: Dict[int, float], total: int) -> Dict[int, int]:
    keys = list(props)
    raw = np.array([props[k] for k in keys], dtype=float) * total
    alloc = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - alloc))[: int(total - alloc.sum())]:
        alloc[i] += 1
    return dict(zip(keys, alloc.tolist()))


def build_windows(y: np.ndarray, initial_classes: List[int], arrivals: Dict[int, Dict[int, float]],
                  mixture: Dict[int, Dict[int, float]], monitoring_rounds: int, window_size: int,
                  fraction: float, rng: np.random.Generator, *,
                  arriving_fraction: Optional[float] = None,
                  arrival_totals: Optional[Dict[int, int]] = None) -> Dict[str, object]:
    """
    One client's monitoring stream. Every class present gives
    `fraction` of its samples to a stream pool; the rest is returned per class. Each
    monitoring round m presents `window_size` events: the classes in `arrivals` with
    round <= m at their stated shares, the remainder distributed among the initial
    classes in this client's own proportions, multiplied by any `mixture` factors
    with round <= m and renormalised. Events are taken from each pool in order, so
    windows are disjoint and no event is presented twice. A pool that runs short is
    recorded in `shortfall` (class -> events missing over the run) and the window is
    smaller by that amount.

    Opt-in arriving_fraction changes only arriving-class pool allocation. Exact
    arrival_totals replace share-based allocation and spread each class over its
    declared remaining windows. Explicit-supply runs refuse any shortfall.
    """
    if not 0 <= fraction <= 1 or (arriving_fraction is not None and not 0 <= arriving_fraction <= 1):
        raise ValueError('stream fractions must lie in [0, 1]')
    totals = {int(c): n for c, n in (arrival_totals or {}).items()}
    onsets = {}
    for r, classes in arrivals.items():
        for c in classes:
            onsets.setdefault(int(c), int(r))
            onsets[int(c)] = min(onsets[int(c)], int(r))
    if any(type(n) is not int or n < 0 or c in initial_classes or c not in onsets
           or not 1 <= onsets[c] <= monitoring_rounds for c, n in totals.items()):
        raise ValueError('arrival_totals requires nonnegative integer counts and declared arriving classes')
    if totals and set(totals) != set(onsets):
        raise ValueError('arrival_totals must cover every arriving class; do not mix shares and totals')
    pools, rest = {}, {}
    for c in np.unique(y):
        c = int(c)
        idx = rng.permutation(np.where(y == c)[0])
        share = arriving_fraction if c not in initial_classes and arriving_fraction is not None else fraction
        n_stream = int(round(share * len(idx)))
        pools[c], rest[c] = idx[:n_stream], idx[n_stream:]
    base = {int(c): float(np.sum(y == c)) for c in initial_classes}
    cursor = {c: 0 for c in pools}
    windows, shortfall = {}, {}
    for m in range(1, monitoring_rounds + 1):
        arrived: Dict[int, float] = {}
        for r, d in arrivals.items():
            if int(r) <= m:
                arrived.update({int(k): float(v) for k, v in d.items()})
        mult: Dict[int, float] = {}
        for r, d in mixture.items():
            if int(r) <= m:
                mult.update({int(k): float(v) for k, v in d.items()})
        rem = max(0.0, 1.0 - sum(arrived.values()))
        w = {c: base[c] * mult.get(c, 1.0) for c in base}
        tot = sum(w.values())
        props = {c: rem * w[c] / tot for c in w} if tot > 0 else {}
        props.update(arrived)
        if totals:
            arrival_counts = {}
            for c, total in totals.items():
                if m >= onsets[c]:
                    ticks = monitoring_rounds - onsets[c] + 1
                    q, extra = divmod(total, ticks)
                    arrival_counts[c] = q + int(m - onsets[c] < extra)
            remaining = window_size - sum(arrival_counts.values())
            if remaining < 0:
                raise ValueError(f'arrival totals exceed window capacity at monitoring round {m}')
            counts = _largest_remainder({c: w[c] / tot for c in w}, remaining) if tot else {}
            if remaining and not tot:
                raise ValueError('window needs initial-class background but none is available')
            counts.update(arrival_counts)
        else:
            counts = _largest_remainder(props, window_size)
        parts = []
        for c, k in counts.items():
            pool = pools.get(c, np.empty(0, dtype=np.int64))
            take = pool[cursor.get(c, 0): cursor.get(c, 0) + k]
            cursor[c] = cursor.get(c, 0) + len(take)
            if len(take) < k:
                shortfall[c] = shortfall.get(c, 0) + (k - len(take))
            parts.append(take)
        windows[m] = (np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64))
    if shortfall and (totals or arriving_fraction is not None):
        raise ValueError(f'explicit stream supply exhausted: {shortfall}')
    return {'windows': windows, 'rest': rest, 'shortfall': shortfall}


def client_roles(y: np.ndarray, cid: int, seed: int, initial_classes: List[int],
                 arrivals: Dict[int, Dict[int, float]], mixture: Dict[int, Dict[int, float]],
                 monitoring_rounds: int, window_size: int, fraction: float,
                 heldout_cap: int = 20000, *, arriving_fraction: Optional[float] = None,
                 arrival_totals: Optional[Dict[int, int]] = None) -> Dict[str, object]:
    """
    Every sample's role at one client, fixed by (seed, cid) before any use. Shared by the
    client, the scaler fit in prepare_dataset and the lifecycle report, so they cannot
    disagree.

    Returns windows, rest, shortfall (from build_windows) plus hist_idx (the rest of the
    initial classes), fit_idx / cal_idx / val_idx (60/20/20 of it) and heldout
    (the rest of each arriving class, capped).

    With arriving_fraction=1, no arriving rows are reserved for that local diagnostic.
    Unpresented rows still remain unlabelled; allocation is not annotation.
    """
    y = np.asarray(y).astype(np.int64).reshape(-1)
    rng = np.random.default_rng(int(seed) * 1000 + int(cid))
    out = build_windows(y, initial_classes, arrivals, mixture, monitoring_rounds, window_size, fraction, rng,
                        arriving_fraction=arriving_fraction, arrival_totals=arrival_totals)
    rest = out['rest']
    parts = [rest[c] for c in initial_classes if c in rest]
    hist_idx = np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64)
    perm = rng.permutation(hist_idx)
    n_fit, n_cal = int(0.6 * len(perm)), int(0.2 * len(perm))
    out.update({'hist_idx': hist_idx, 'fit_idx': perm[:n_fit], 'cal_idx': perm[n_fit:n_fit + n_cal],
                'val_idx': perm[n_fit + n_cal:],
                'heldout': {int(c): idx[:heldout_cap] for c, idx in rest.items() if c not in initial_classes and len(idx)}})
    return out


# ----------------------------------------------------------------------------- provisional baselines
def two_proportion_z(f_win: int, n_win: int, f_ref: int, n_ref: int, prior: float = 0.5) -> float:
    """
    Pooled two-proportion z between a window (f_win of n_win flagged) and a reference
    sample (f_ref of n_ref), with a Jeffreys-smoothed pooled rate so that zero flags in
    either sample give a finite, small statistic rather than a division by a floor,
    so that 0 of 25 against 1 of 100 does not alarm.
    """
    if n_win <= 0 or n_ref <= 0:
        return float('nan')
    p_pool = (f_win + f_ref + prior) / (n_win + n_ref + 2 * prior)
    se = float(np.sqrt(p_pool * (1 - p_pool) * (1.0 / n_win + 1.0 / n_ref)))
    return float((f_win / n_win - f_ref / n_ref) / se)


def eligible_audit_mask(roles: np.ndarray, uses: np.ndarray, labels: np.ndarray, known: List[int],
                        versions: Optional[np.ndarray] = None, current_version: Optional[int] = None,
                        regions: Optional[np.ndarray] = None,
                        inherits: Optional[Dict[int, List[int]]] = None) -> np.ndarray:
    """
    Which annotated samples may define normal behaviour for a provisional baseline:
    a uniform draw assigned to calibration use, so it neither fitted the reference nor
    validates it, and a label the detector version already knows. A whole-window audit
    label is uniform under any routing. A regional label was uniform only within a
    region of the routing model it was drawn under, so it counts only for that version:
    a new version samples its regions afresh, so unconfirmed novelty cannot enter a baseline
    before discovery. The label establishes eligibility only;
    routing and scoring of the sample never read it.
    """
    roles = np.asarray(roles, dtype=object); uses = np.asarray(uses, dtype=object)
    base = (uses == 'cal') & np.isin(np.asarray(labels), list(known))
    audit = base & (roles == 'audit')                       # uniform over the window: valid under any routing
    regional = base & (roles == 'regioncal')                # uniform within a region of one routing model only
    if versions is not None and current_version is not None:
        versions = np.asarray(versions)
        under = versions == int(current_version)
        # A regional label drawn under an earlier version counts for the region a
        # routing refresh left unaffected, which the version names in `inherits`
        if inherits and regions is not None:
            regions = np.asarray(regions)
            for r, vs in inherits.items():
                under = under | ((regions == int(r)) & np.isin(versions, [int(v) for v in vs]))
        regional = regional & under
    return audit | regional


def provisional_baseline(flagged_in_region: np.ndarray, min_n: int) -> Optional[Dict[str, float]]:
    """
    Baseline for a region without an MMD null, from eligible audit samples the frozen
    model routes to that region (see eligible_audit_mask), scored under the version's
    reference and threshold. Misrouted known-class samples belong to the region's
    population and are included; nothing is selected by true class beyond eligibility.
    None below `min_n` labels: the region stays unmonitored. An experimental heuristic,
    not calibrated monitoring.
    """
    n = int(len(flagged_in_region))
    if n < min_n:
        return None
    return {'provisional': True, 'cal_n': n, 'cal_flags': int(np.sum(flagged_in_region))}


def rate_supported(entry: Dict[str, float]) -> bool:
    """Whether a region's calibration supports its rate statistic: under procedure version
    2, enough calibration rows of half B for the rate evidence; under version 1, a bootstrap
    null of at least two windows with a defined mean and spread."""
    if 'N' in entry:
        from regional_evidence import effective_support
        return effective_support(entry)[3]
    return bool(int(entry.get('n', 0)) >= 2 and np.isfinite(entry.get('mu_rate', np.nan))
                and np.isfinite(entry.get('sd_rate', np.nan)))


def regions_needing_refresh(null: Dict[int, Dict[str, float]], audit_counts: Dict[int, int], min_n: int) -> List[int]:
    """
    Regions whose rate null lacks support (fewer than two windows or undefined) and
    whose provisional baseline is absent or rests on fewer audit labels than are now
    available, given at least `min_n` are available.
    """
    out = []
    for r, st in null.items():
        supported = rate_supported(st)
        if supported:
            continue
        have = int(audit_counts.get(r, 0))
        if have >= min_n and have > int(st.get('cal_n', 0)):
            out.append(r)
    return out


# ----------------------------------------------------------------------------- routing
def route_numpy(weights: List[np.ndarray], X: np.ndarray, neuron_class: Dict[int, int],
                batch: int = 65536) -> np.ndarray:
    """
    Predicted dataset class under the model's weights (Flatten, Dense relu, Dense relu,
    Dense softmax, as in model.py), computed in NumPy so a frozen version can route
    without a Keras model of its own shape. Neurons without a class (the Other neuron)
    map to -1.
    """
    W1, b1, W2, b2, W3, b3 = [np.asarray(w, dtype=np.float32) for w in weights[:6]]
    lut = np.full(W3.shape[1], -1, dtype=np.int64)
    for k, c in neuron_class.items():
        if 0 <= int(k) < len(lut):
            lut[int(k)] = int(c)
    X = np.asarray(X, dtype=np.float32)
    if not len(X):
        # An empty population routes to an empty answer. `reshape(0, -1)` raises rather
        # than returning it, because there are no elements to infer the free dimension
        # from, and several callers pass a selection that can legitimately be empty, such
        # as a class this client holds no row of.
        return np.empty(0, dtype=np.int64)
    X = X.reshape(len(X), -1)
    out = np.empty(len(X), dtype=np.int64)
    for i in range(0, len(X), batch):
        h = np.maximum(X[i:i + batch] @ W1 + b1, 0.0)
        h = np.maximum(h @ W2 + b2, 0.0)
        out[i:i + batch] = lut[(h @ W3 + b3).argmax(1)]
    return out


# ----------------------------------------------------------------------------- versions
@dataclass(frozen=True)
class ReferenceRevision:
    """
    One reference for one class, as a version put it into service. A class may hold
    several over a run, and a revision is identified by the class, where the reference
    came from, and the version that introduced it. A shared
    reference also carries the round the server published it, so that two publications of
    the same class are separate revisions.
    """

    cls: int
    source: str                             # 'historical', 'shared' or 'local'
    introduced_in: int                      # the version number that put it into service
    published_round: Optional[int] = None   # shared references only

    @property
    def revision_id(self) -> str:
        where = f'{self.source}@r{self.published_round}' if self.source == 'shared' else self.source
        return f'c{int(self.cls)}:{where}:v{int(self.introduced_in)}'

    def as_dict(self) -> Dict[str, object]:
        return {'cls': int(self.cls), 'source': str(self.source),
                'introduced_in': int(self.introduced_in),
                'published_round': None if self.published_round is None else int(self.published_round),
                'revision_id': self.revision_id}


class DetectorVersion:
    """
    A frozen monitoring version: reference statistics and threshold, the routing
    model's weights, the kernel bandwidth, and per-region null statistics of the
    flagged rate and the within-region MMD.

    `null` holds two things with different lifetimes. The calibration null is computed
    once when the version is built and never changes. The provisional baseline of a
    region is built from audit labels that arrive later and is refreshed on a schedule.
    SnapshotStore keeps them in separate files so that the accepted detector is never
    rewritten.

    Under the regional tests of procedure version 2 the calibration part of a region's
    entry is `EVIDENCE_KEYS` instead: `N` calibration rows of half B routed to the region,
    `F` of them flagged, `M` reference rows for the MMD, and the support each statistic
    needs. The reference rows themselves are kept by index in `reference_rows`. Acquired
    calibration labels of half B add to a region that lacks support through the baseline
    keys, which change after acceptance (`regional_evidence.effective_support`).
    """

    CALIBRATION_KEYS = ('n', 'mu_rate', 'sd_rate', 'mu_mmd', 'sd_mmd')
    EVIDENCE_KEYS = ('N', 'F', 'M', 'rate_min', 'mmd_min')
    # `aug_rows` is procedure version 2's: the acquired calibration labels of half B that add
    # support to a region whose historical rows lack it, counted by `cal_n` and `cal_flags`
    BASELINE_KEYS = ('provisional', 'cal_n', 'cal_flags', 'aug_rows')

    def __init__(self, number: int, ref: ReferenceStats, weights: List[np.ndarray], gamma: float,
                 null: Dict[int, Dict[str, float]], created_round: int, known: List[int],
                 neuron_class: Dict[int, int],
                 revisions: Optional[Dict[int, ReferenceRevision]] = None,
                 inherits: Optional[Dict[int, List[int]]] = None,
                 reference_rows: Optional[Dict[int, np.ndarray]] = None,
                 evidence: Optional[Dict[str, int]] = None):
        self.number = number
        # Procedure version 2 only: each region's MMD reference rows, as row indices of the
        # client's data, and the evidence settings the version was built under. None for a
        # version-1 detector, which carries bootstrap nulls in `null` instead.
        self.reference_rows = (None if reference_rows is None else
                               {int(r): np.asarray(v, dtype=np.int64) for r, v in reference_rows.items()})
        self.evidence = None if evidence is None else {str(k): int(v) for k, v in evidence.items()}
        # The regions a routing refresh left unaffected keep the regional calibration labels drawn under the versions named
        # here, because a label uniform within a region whose membership did not change is
        # still uniform within it. Empty for every version that is not a refresh.
        self.inherits = {int(r): [int(v) for v in vs] for r, vs in (inherits or {}).items()}
        self.ref = ref
        self.weights = [np.asarray(w) for w in weights]
        self.gamma = gamma
        self.null = null              # region -> {'mu_rate','sd_rate','mu_mmd','sd_mmd','n'}
        self.created_round = created_round
        self.known = list(known)      # dataset classes the reference contains
        self.neuron_class = {int(k): int(v) for k, v in neuron_class.items()}   # frozen model neuron -> class
        self.revisions = {int(c): r for c, r in (revisions or {}).items()}      # class -> ReferenceRevision

    @property
    def regions(self) -> List[int]:
        return sorted(set(self.neuron_class.values())) + [-1]

    @property
    def version_id(self) -> str:
        """
        A name for this snapshot, from what the detector is rather than when it was
        written, so that saving the same version twice is not a conflict and saving a
        different detector under the same number is.

        Every part of the accepted detector enters the digest: the routing weights and
        the neuron mapping that decide the regions, the reference means, the tied
        precision and each class's own precision that decide the score, the threshold
        that decides a flag, the kernel bandwidth, the calibration null and the
        revisions. Only the provisional baselines are left out, because they change
        after acceptance and live in their own file. Floats go in at full precision
        through `repr` and `tobytes`, never through a rounded format.
        """
        h = hashlib.md5()

        def text(value):
            h.update(str(value).encode())
            h.update(b'|')

        def number(value):
            h.update(repr(float(value)).encode())      # round-trippable, unlike a %g format
            h.update(b'|')

        def array(a):
            a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
            text(a.shape)
            h.update(a.tobytes())
            h.update(b'|')

        text(int(self.number))
        text(int(self.created_round))
        text([int(c) for c in self.known])
        text(sorted((int(k), int(v)) for k, v in self.neuron_class.items()))
        text(sorted((int(r), sorted(int(v) for v in vs)) for r, vs in getattr(self, 'inherits', {}).items()))
        text([int(c) for c in self.ref.classes])       # order decides which distance is which
        number(self.ref.shrink)
        text('none' if self.ref.threshold is None else repr(float(self.ref.threshold)))
        number(self.gamma)
        for c in sorted(self.ref.means):
            text(int(c))
            array(self.ref.means[c])
        text('tied')
        array(self.ref.precision) if self.ref.precision is not None else text('none')
        for c in sorted(self.ref.class_precision):
            text(int(c))
            array(self.ref.class_precision[c])
        text('weights')
        for w in self.weights:
            array(w)
        text('null')
        for r in sorted(self.null):
            text(int(r))
            for k in self.CALIBRATION_KEYS:
                text(repr(float(self.null[r].get(k, float('nan')))))
            if 'N' in self.null[r]:
                for k in self.EVIDENCE_KEYS:
                    text(repr(self.null[r].get(k)))
        if getattr(self, 'reference_rows', None) is not None:
            # version 2: the reference rows and the settings the evidence is computed at
            text('reference_rows')
            for r in sorted(self.reference_rows):
                text(int(r))
                h.update(np.ascontiguousarray(self.reference_rows[r], dtype=np.int64).tobytes())
                h.update(b'|')
            text(sorted((self.evidence or {}).items()))
        text('revisions')
        for c in sorted(self.revisions):
            text(self.revisions[c].revision_id)
        return f'v{int(self.number)}-{h.hexdigest()[:10]}'

    @property
    def revision_ids(self) -> List[str]:
        return [self.revisions[c].revision_id for c in sorted(self.revisions)]

    def route(self, X: np.ndarray) -> np.ndarray:
        return route_numpy(self.weights, X, self.neuron_class)

    def baselines(self) -> Dict[int, Dict[str, float]]:
        """The provisional baselines: the part of the null that changes after acceptance."""
        return {int(r): {k: st[k] for k in self.BASELINE_KEYS if k in st}
                for r, st in self.null.items() if st.get('provisional')}

    def frozen(self) -> "DetectorVersion":
        """A copy holding the calibration null alone: what a snapshot file stores."""
        v = copy.copy(self)
        v.null = {int(r): {k: st[k] for k in self.CALIBRATION_KEYS + self.EVIDENCE_KEYS if k in st}
                  for r, st in self.null.items()}
        return v

    @property
    def regional_tests(self) -> bool:
        """Whether this version monitors with the regional tests of procedure version 2."""
        return getattr(self, 'reference_rows', None) is not None

    def apply_baselines(self, baselines: Dict[int, Dict[str, float]]) -> None:
        for r, b in (baselines or {}).items():
            self.null.setdefault(int(r), {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
                                          'mu_mmd': float('nan'), 'sd_mmd': float('nan')}).update(b)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(self, fh)
        os.replace(tmp, path)

    @staticmethod
    def load(path: str) -> Optional["DetectorVersion"]:
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as fh:
            return pickle.load(fh)


@dataclass
class SharedReference:
    """
    A reference the server published for one class from the moments its sites released,
    with an attribution record: which clients contributed, how many samples each, the
    versions they drew them under, and the round of publication. The pooling itself needs
    only the totals; the record serves attribution of each published reference.
    """

    cls: int
    n: int
    mean: List[float]
    cov: List[List[float]]
    contributors: Dict[str, int]                 # client id -> samples contributed
    versions: Dict[str, Dict[str, int]]          # client id -> version -> samples
    published_round: int

    def as_dict(self) -> Dict[str, object]:
        return {'cls': int(self.cls), 'n': int(self.n), 'mean': list(self.mean),
                'cov': [list(row) for row in self.cov],
                'contributors': {str(k): int(v) for k, v in self.contributors.items()},
                'versions': {str(k): {str(a): int(b) for a, b in v.items()}
                             for k, v in self.versions.items()},
                'published_round': int(self.published_round)}

    @staticmethod
    def from_dict(d: Dict) -> "SharedReference":
        return SharedReference(cls=int(d['cls']), n=int(d['n']), mean=list(d['mean']),
                               cov=[list(r) for r in d['cov']],
                               contributors={str(k): int(v) for k, v in d.get('contributors', {}).items()},
                               versions={str(k): {str(a): int(b) for a, b in v.items()}
                                         for k, v in d.get('versions', {}).items()},
                               published_round=int(d['published_round']))

    @property
    def revision(self) -> "ReferenceRevision":
        """The revision a client adopting this publication records. Two publications of the
        same class are separate revisions, so a client that rejected one may retry the next."""
        return ReferenceRevision(int(self.cls), 'shared', -1, int(self.published_round))

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.mean, dtype=np.float64), np.asarray(self.cov, dtype=np.float64)


def shared_reference_path(state_dir: str, cls: int) -> str:
    return os.path.join(state_dir, f'shared_reference_{int(cls)}.json')


def load_shared_reference(state_dir: str, cls: int) -> Optional[SharedReference]:
    path = shared_reference_path(state_dir, cls)
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return SharedReference.from_dict(json.load(fh))


def save_shared_reference(state_dir: str, ref: SharedReference) -> None:
    os.makedirs(state_dir, exist_ok=True)
    path = shared_reference_path(state_dir, ref.cls)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(ref.as_dict(), fh)
    os.replace(tmp, path)


def moments_path(state_dir: str, cid: int) -> str:
    return os.path.join(state_dir, f'client_{int(cid)}_moments.json')


def load_moments(state_dir: str, cid: int) -> Dict[int, Dict]:
    """A client's last released report, which is cumulative and replaces its predecessor,
    so this is also the record of what the server has already been given."""
    path = moments_path(state_dir, cid)
    if not os.path.isfile(path):
        return {}
    with open(path) as fh:
        return {int(k): v for k, v in json.load(fh).items()}


def save_moments(state_dir: str, cid: int, report: Dict[int, Dict]) -> None:
    os.makedirs(state_dir, exist_ok=True)
    path = moments_path(state_dir, cid)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump({str(k): v for k, v in sorted(report.items())}, fh)
    os.replace(tmp, path)


def scores_path(state_dir: str, cid: int) -> str:
    return os.path.join(state_dir, f'client_{int(cid)}_scores.json')


def append_scores(state_dir: str, cid: int, server_round: int, entry: Dict) -> None:
    """
    Keep one round's score distributions for this client. This is a measurement file, read by
    the report and by nothing the run does, so it is written beside the per-client
    reports rather than into the Flower metrics, which stay scalars.

    A round already written keeps what it wrote: a repeated round would mean the run was
    restarted over its own output, and the first pass is the one that monitored.
    """
    os.makedirs(state_dir, exist_ok=True)
    path = scores_path(state_dir, cid)
    out = {}
    if os.path.isfile(path):
        try:
            with open(path) as fh:
                out = json.load(fh)
        except ValueError:
            out = {}
    out.setdefault(str(int(server_round)), entry)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(out, fh)
    os.replace(tmp, path)


class SnapshotConflict(Exception):
    """A version number already names a different detector. Never overwrite a snapshot."""


class SnapshotPointerError(Exception):
    """The state names a version the store does not hold, or holds under another identifier."""


class SnapshotStore:
    """
    Every accepted detector version of one client, immutable under its own identifier,
    with the version in service named by a pointer in the client's state file. Keeping
    every version gives a client whose reference for a class fails a later check a
    version to fall back to.

    Layout under the run's annotation directory:

      client_<cid>_versions/v<k>.pkl            the detector as accepted, written once
      client_<cid>_versions/v<k>_baselines.json the provisional baselines of version k,
                                                rewritten as audit labels arrive
      client_<cid>_versions/index.json          number -> identifier, round, revisions

    The pointer lives in `client_<cid>_state.json` under `active_version`, so that the
    round that writes the client's state is the round that changes what is in service.
    """

    def __init__(self, state_dir: str, cid: int):
        self.dir = os.path.join(state_dir, f'client_{cid}_versions')
        self.index_path = os.path.join(self.dir, 'index.json')

    def path(self, number: int) -> str:
        return os.path.join(self.dir, f'v{int(number)}.pkl')

    def baseline_path(self, number: int) -> str:
        return os.path.join(self.dir, f'v{int(number)}_baselines.json')

    def index(self) -> Dict[int, Dict[str, object]]:
        if not os.path.isfile(self.index_path):
            return {}
        with open(self.index_path) as fh:
            return {int(k): v for k, v in json.load(fh).items()}

    def numbers(self) -> List[int]:
        return sorted(self.index())

    def next_number(self) -> int:
        """
        The number a new version takes: one above the highest ever accepted, never one
        above the version in service. After a rollback the pointer sits below the
        highest snapshot, and `active.number + 1` would reuse a number that already
        names a different detector.
        """
        nums = self.numbers()
        return (max(nums) + 1) if nums else 0

    def revisions_by_version(self) -> Dict[int, List[str]]:
        """Which reference revisions each accepted snapshot holds, for fallback selection."""
        return {k: [str(r) for r in v.get('revisions', [])] for k, v in self.index().items()}

    def _record(self, version: DetectorVersion, vid: str) -> None:
        """Put this version in the index, replacing any entry for the same number. Writing
        the same entry twice changes nothing, so a retry can call it to repair an index a
        previous attempt never reached."""
        idx = self.index()
        idx[int(version.number)] = {'version_id': vid, 'created_round': int(version.created_round),
                                    'classes': sorted(int(c) for c in version.known),
                                    'revisions': version.revision_ids,
                                    'revision_detail': [version.revisions[c].as_dict()
                                                        for c in sorted(version.revisions)]}
        tmp = self.index_path + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump({str(k): v for k, v in sorted(idx.items())}, fh, indent=1)
        os.replace(tmp, self.index_path)

    def save(self, version: DetectorVersion) -> str:
        """
        Write the snapshot and record it in the index. Writing the same version twice is
        allowed and changes nothing; a different detector under the same number raises,
        because a run that reuses a version number has lost the provenance the fallback
        reads.

        The snapshot is written before the index, so a run interrupted between the two
        leaves a snapshot no index names and the fallback cannot see. A retry that finds
        an identical snapshot repairs the index before returning.
        """
        os.makedirs(self.dir, exist_ok=True)
        vid = version.version_id
        if os.path.isfile(self.path(version.number)):
            existing = DetectorVersion.load(self.path(version.number))
            if existing is not None and existing.version_id != vid:
                raise SnapshotConflict(
                    f'version {version.number} is already {existing.version_id}, not {vid}')
            self._record(version, vid)
            return vid
        version.frozen().save(self.path(version.number))
        self._record(version, vid)
        return vid

    def save_baselines(self, version: DetectorVersion) -> None:
        """
        The provisional baselines of a version that the store already holds. The stored
        detector is read back and its identifier checked, so baselines can never be
        written against a version number that names something else.
        """
        stored = DetectorVersion.load(self.path(version.number))
        if stored is None:
            raise SnapshotPointerError(
                f'no snapshot for version {version.number}: save it before its baselines')
        if stored.version_id != version.version_id:
            raise SnapshotPointerError(
                f'baselines of {version.version_id} do not belong to stored {stored.version_id}')
        tmp = self.baseline_path(version.number) + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump({str(r): b for r, b in version.baselines().items()}, fh)
        os.replace(tmp, self.baseline_path(version.number))

    def load(self, number: Optional[int]) -> Optional[DetectorVersion]:
        """The snapshot with its baselines applied: the version as it stands now."""
        if number is None:
            return None
        version = DetectorVersion.load(self.path(number))
        if version is None:
            return None
        if os.path.isfile(self.baseline_path(number)):
            with open(self.baseline_path(number)) as fh:
                version.apply_baselines({int(k): v for k, v in json.load(fh).items()})
        return version

    def active(self, cstate: Dict) -> Optional[DetectorVersion]:
        """
        The version in service. An empty pointer means the client has none yet; a
        populated one that names a missing snapshot, or a snapshot under another
        identifier, is a broken run directory and raises rather than silently starting
        the client again at version 0. A pointer carrying a number without an identifier
        is half written and raises too: `set_active` only ever writes the pair.
        """
        number = cstate.get('active_version')
        expected = cstate.get('active_version_id')
        if number is None and expected is None:
            return None
        if number is None or expected is None:
            raise SnapshotPointerError(
                f'half-written pointer: version {number!r}, identifier {expected!r}')
        version = self.load(int(number))
        if version is None:
            raise SnapshotPointerError(
                f'state names version {number}, which {self.dir} does not hold')
        if version.version_id != str(expected):
            raise SnapshotPointerError(
                f'state names version {number} as {expected}, the store holds {version.version_id}')
        return version

    def set_active(self, cstate: Dict, version: DetectorVersion) -> None:
        """Move the pointer. Number and identifier always move together, so a rollback
        cannot leave the identifier of the version it left behind."""
        cstate['active_version'] = int(version.number)
        cstate['active_version_id'] = version.version_id


def null_statistics(X_cal: np.ndarray, y_cal: np.ndarray, region_cal: np.ndarray,
                    X_fit: np.ndarray, region_fit: np.ndarray, flagged_cal: np.ndarray,
                    regions: List[int], window_size: int, gamma: float,
                    rng: np.random.Generator, n_windows: int = 30, mixture_alpha: float = 50.0,
                    n_mmd: int = 2500, min_region: int = 50) -> Dict[int, Dict[str, float]]:
    """
    Null distribution of the per-region flagged rate and MMD from bootstrap windows of
    the calibration set. Each window draws its class mixture from a Dirichlet around
    the calibration proportions (concentration `mixture_alpha`), then samples within
    class without replacement, like a fresh window, so the null covers mixture
    variation.
    """
    classes = np.unique(y_cal)
    p = np.array([(y_cal == c).mean() for c in classes])
    by_class = {int(c): np.where(y_cal == c)[0] for c in classes}
    rates = {r: [] for r in regions}
    mmds = {r: [] for r in regions}
    for _ in range(n_windows):
        mix = rng.dirichlet(mixture_alpha * p + 1e-6)
        counts = rng.multinomial(window_size, mix)
        sel = np.concatenate([rng.choice(by_class[int(c)], size=min(k, len(by_class[int(c)])), replace=False)
                              for c, k in zip(classes, counts) if k > 0])
        st = region_statistics(X_fit, region_fit, X_cal[sel], region_cal[sel], flagged_cal[sel],
                               regions, gamma, rng, n_mmd=n_mmd, min_region=min_region)
        for r in regions:
            if st[r]['n'] >= min_region:
                rates[r].append(st[r]['flagged'] / st[r]['n'])
            if np.isfinite(st[r]['mmd']):
                mmds[r].append(st[r]['mmd'])
    out = {}
    for r in regions:
        rr, mm = np.array(rates[r]), np.array(mmds[r])
        out[r] = {
            'n': int(len(rr)),
            'mu_rate': float(rr.mean()) if len(rr) else float('nan'),
            'sd_rate': float(rr.std(ddof=1)) if len(rr) > 1 else float('nan'),
            'mu_mmd': float(mm.mean()) if len(mm) else float('nan'),
            'sd_mmd': float(mm.std(ddof=1)) if len(mm) > 1 else float('nan'),
        }
    return out


def region_z(stat: Dict[str, float], null: Optional[Dict[str, float]]) -> Tuple[float, float]:
    """z of a window's flagged rate and MMD against a region's null. NaN where undefined."""
    if not null or stat['n'] == 0:
        return float('nan'), float('nan')
    z_rate = float('nan'); z_mmd = float('nan')
    mu, sd = null.get('mu_rate', float('nan')), null.get('sd_rate', float('nan'))
    if np.isfinite(mu) and np.isfinite(sd):
        floor = float(np.sqrt(max(mu, 1e-6) * (1 - min(mu, 1 - 1e-6)) / stat['n']))
        z_rate = (stat['flagged'] / stat['n'] - mu) / max(sd, floor, 1e-9)
    mu, sd = null.get('mu_mmd', float('nan')), null.get('sd_mmd', float('nan'))
    if np.isfinite(mu) and np.isfinite(sd) and np.isfinite(stat['mmd']):
        z_mmd = (stat['mmd'] - mu) / max(sd, 1e-9)
    return z_rate, z_mmd
