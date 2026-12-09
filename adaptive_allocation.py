"""Adaptive annotation allocation.

The session portion of a round is spent in four parts: the reserve, a
protected investigation share, a discretionary share from which a taper drops the
candidates of sufficiently learned classes before any label is revealed, and a
scarce-class draw, half exploratory and half ranked by the global model's probability for
the class. Replay of scarce classes in training is a separate factor.

Nothing here reads an observation's label before it is revealed. The functions take
features, the received model's weights, the detector's scores and threshold, and labels
already in the ledger; none takes the client's label array.
`tests/test_adaptive_allocation.py` checks this.
"""
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Default parameter values.
RHO = 0.30              # protected investigation, share of the targeted remainder
SIGMA = 0.30            # scarce-class draw, share of the targeted remainder
TAU = 0.95              # entry bar for both Wilson lower bounds
DELTA = 0.05            # a tapered class is restored below TAU - DELTA
KAPPA = 0.90            # the model's probability that makes a candidate confidently classified
S_ACQ = 1000            # acquisition hypothesis: distinct trainable labels worth acquiring
EVIDENCE_WINDOW = 10    # presentation rounds r - 10 to r - 1 inform the decision at round r
Z_ONE_SIDED_95 = 1.6448536269514722

# The purposes whose labels are uniform over a whole window, and so may evidence a taper.
UNIFORM_EVIDENCE_PURPOSES = ('reserve', 'audit')

# Replay: a class with n released rows is presented min(REPLAY_TARGET_CAP,
# REPLAY_TARGET_MULTIPLE*n) times in all, counting its real rows.
REPLAY_TARGET_CAP = 1000
REPLAY_TARGET_MULTIPLE = 20

ALLOCATIONS = ('current', 'adaptive')


# ------------------------------------------------------------------ the taper decision
def wilson_lower(k: int, n: int, z: float = Z_ONE_SIDED_95) -> Optional[float]:
    """One-sided Wilson lower bound for k successes in n. None when n is zero: an empty
    denominator has no bound, and the caller treats that as 'no taper'."""
    n, k = int(n), int(k)
    if n <= 0:
        return None
    p = k/n
    denom = 1 + z*z/n
    centre = p + z*z/(2*n)
    spread = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))
    return (centre - spread)/denom


def presentation_rounds(windows: Dict[int, np.ndarray], n_rows: int, initial_training_rounds: int) -> np.ndarray:
    """The round each row was presented in, -1 for rows no window presents."""
    out = np.full(int(n_rows), -1, dtype=np.int64)
    for m, w in windows.items():
        out[np.asarray(w, dtype=np.int64)] = int(m) + int(initial_training_rounds)
    return out


def evidence_rows(ledger_indices: np.ndarray, ledger_purposes: np.ndarray, ledger_uses: np.ndarray,
                  presented: np.ndarray, server_round: int, window: int = EVIDENCE_WINDOW) -> np.ndarray:
    """Positions, within the ledger arrays, of the uniform validation labels that may
    evidence a taper at `server_round`: the reserve and the audit's `val` labels, presented
    in rounds `server_round - window` to `server_round - 1`."""
    idx = np.asarray(ledger_indices, dtype=np.int64)
    if not len(idx):
        return np.empty(0, dtype=np.int64)
    when = presented[idx]
    keep = (np.isin(np.asarray(ledger_purposes, dtype=object), UNIFORM_EVIDENCE_PURPOSES)
            & (np.asarray(ledger_uses, dtype=object) == 'val')
            & (when >= int(server_round) - int(window)) & (when <= int(server_round) - 1))
    return np.flatnonzero(keep)


def class_bounds(labels: np.ndarray, predicted: np.ndarray, cls: int) -> Dict[str, Optional[float]]:
    """Recall and precision of `cls` on revealed evidence, with their Wilson lower bounds."""
    labels, predicted = np.asarray(labels), np.asarray(predicted)
    n_r = int((labels == cls).sum())
    k_r = int(((labels == cls) & (predicted == cls)).sum())
    n_p = int((predicted == cls).sum())
    k_p = k_r
    return {'n_recall': n_r, 'k_recall': k_r, 'n_precision': n_p, 'k_precision': k_p,
            'lb_recall': wilson_lower(k_r, n_r), 'lb_precision': wilson_lower(k_p, n_p)}


def taper_decision(was_tapered: bool, bounds: Dict[str, Optional[float]],
                   tau: float = TAU, delta: float = DELTA) -> bool:
    """Enter at tau on both bounds; stay while both stay at tau - delta; an undefined bound
    (an empty denominator) never enters and clears an existing taper at once."""
    lr, lp = bounds['lb_recall'], bounds['lb_precision']
    if lr is None or lp is None:
        return False
    bar = (tau - delta) if was_tapered else tau
    return lr >= bar and lp >= bar


def update_tapers(previous: Dict[int, bool], previous_known: Optional[Sequence[int]],
                  known: Sequence[int], labels: np.ndarray, predicted: np.ndarray,
                  tau: float = TAU, delta: float = DELTA) -> Tuple[Dict[int, bool], Dict[int, Dict]]:
    """Every known class's taper state for this round, and the evidence behind it.

    A head change (the known set differs from last round's) clears every taper, so each
    class must meet the entry criteria afresh with the received model. The criteria are per
    class, so a newly added class does not block tapering elsewhere."""
    known = sorted(int(c) for c in known)
    head_changed = previous_known is None or sorted(int(c) for c in previous_known) != known
    state, evidence = {}, {}
    for c in known:
        b = class_bounds(labels, predicted, c)
        was = False if head_changed else bool(previous.get(c, False))
        state[c] = taper_decision(was, b, tau, delta)
        evidence[c] = {**b, 'was': was, 'head_changed': head_changed}
    return state, evidence


# ------------------------------------------------------------------ the model's outputs
def neuron_probabilities(weights: List[np.ndarray], X: np.ndarray, batch: int = 65536) -> np.ndarray:
    """Softmax over the output neurons, the same network as `annotation.route_numpy`."""
    W1, b1, W2, b2, W3, b3 = [np.asarray(w, dtype=np.float32) for w in weights[:6]]
    X = np.asarray(X, dtype=np.float32).reshape(len(X), -1) if len(X) else np.empty((0, W1.shape[0]), np.float32)
    out = np.empty((len(X), W3.shape[1]), dtype=np.float64)
    for i in range(0, len(X), batch):
        h = np.maximum(X[i:i + batch] @ W1 + b1, 0.0)
        h = np.maximum(h @ W2 + b2, 0.0)
        z = (h @ W3 + b3).astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        out[i:i + batch] = e/e.sum(axis=1, keepdims=True)
    return out


def class_probability(weights: List[np.ndarray], X: np.ndarray, neuron_of_class: Dict[int, int], cls: int) -> np.ndarray:
    """The model's probability for dataset class `cls`, zero where the class has no output."""
    if int(cls) not in neuron_of_class or not len(X):
        return np.zeros(len(X))
    return neuron_probabilities(weights, X)[:, int(neuron_of_class[int(cls)])]


def taper_filter(candidates: np.ndarray, feats: np.ndarray, weights: List[np.ndarray],
                 class_of_neuron: Dict[int, int], tapered: Iterable[int],
                 detector_scores: np.ndarray, detector_threshold: float,
                 kappa: float = KAPPA) -> Tuple[np.ndarray, Dict[int, int]]:
    """Keep every discretionary candidate except those of a tapered class that are both
    confidently classified (probability at least kappa) and unflagged (detector score below
    its threshold). Returns the kept rows and the count dropped per class."""
    candidates = np.asarray(candidates, dtype=np.int64)
    tapered = {int(c) for c in tapered}
    if not len(candidates) or not tapered:
        return candidates, {}
    probs = neuron_probabilities(weights, feats[candidates])
    top = probs.argmax(axis=1)
    conf = probs[np.arange(len(candidates)), top]
    cls = np.array([class_of_neuron.get(int(n), -1) for n in top], dtype=np.int64)
    unflagged = np.asarray(detector_scores) < float(detector_threshold)
    drop = np.isin(cls, list(tapered)) & (conf >= float(kappa)) & unflagged
    dropped = {int(c): int(((cls == c) & drop).sum()) for c in tapered if ((cls == c) & drop).any()}
    return candidates[~drop], dropped


def excluding(rows: Iterable[int], index: np.ndarray,
              aligned: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """`index` without `rows`, and `aligned` (an array in step with `index`, or None) cut
    with it, so a backlog's scores or a window's regions stay aligned with their rows.
    It keeps the candidates the taper dropped out of every later draw of the round."""
    index = np.asarray(index)
    keep = ~np.isin(index, np.asarray(list(rows), dtype=np.int64))
    return index[keep], (None if aligned is None else np.asarray(aligned)[keep])


# ------------------------------------------------------------------ allocation
def split_portion(room: int, scarce_eligible: bool, rho: float = RHO, sigma: float = SIGMA) -> Tuple[int, int, int]:
    """The targeted remainder's protected (b), scarce (c) and discretionary (d) parts. (c) is
    zero when no class is eligible, and its share is then (d)'s."""
    room = max(0, int(room))
    b = int(math.floor(rho*room))
    c = int(math.floor(sigma*room)) if scarce_eligible else 0
    return b, c, room - b - c


def scarce_classes(known: Sequence[int], initial: Sequence[int], tapered: Dict[int, bool],
                   trainable_counts: Dict[int, int], s_acq: int = S_ACQ) -> List[int]:
    """Confirmed classes, not tapered, whose local trainable labels are below S_ACQ."""
    return sorted(int(c) for c in known
                  if int(c) not in {int(i) for i in initial}
                  and not tapered.get(int(c), False)
                  and int(trainable_counts.get(int(c), 0)) < int(s_acq))


def rotated(classes: Sequence[int], server_round: int) -> List[int]:
    """Class order starting at position `round mod k`, so the odd labels rotate."""
    classes = sorted(int(c) for c in classes)
    if not classes:
        return []
    start = int(server_round) % len(classes)
    return classes[start:] + classes[:start]


def class_shares(total: int, classes: Sequence[int], server_round: int) -> Dict[int, int]:
    """Equal shares, the remainder one label at a time in the rotated order."""
    order = rotated(classes, server_round)
    if not order or int(total) <= 0:
        return {c: 0 for c in order}
    base, rem = divmod(int(total), len(order))
    return {c: base + (1 if i < rem else 0) for i, c in enumerate(order)}


def halves(share: int) -> Tuple[int, int]:
    """(exploratory, ranked): an odd share gives the extra label to the ranked half."""
    explore = int(share)//2
    return explore, int(share) - explore


def ranked_pick(pool: np.ndarray, probability: np.ndarray, k: int) -> np.ndarray:
    """The k rows of `pool` with the highest probability, ties broken by row index."""
    pool = np.asarray(pool, dtype=np.int64)
    if int(k) <= 0 or not len(pool):
        return np.empty(0, dtype=np.int64)
    order = np.lexsort((pool, -np.asarray(probability, dtype=np.float64)))
    return pool[order[:int(k)]]


# ------------------------------------------------------------------ replay
def extras_for(n: int) -> int:
    """The targeted extra presentations for a class with n released real rows."""
    n = int(n)
    return max(0, min(REPLAY_TARGET_CAP, REPLAY_TARGET_MULTIPLE*n) - n)


def replay_positions(row_labels: np.ndarray, arriving: Sequence[int],
                     rng: np.random.Generator) -> Tuple[np.ndarray, Dict[int, int]]:
    """Positions, into the round's fitting rows, of the extra presentations: for each
    arriving class, `extras_for(n)` drawn with replacement from that class's own released
    rows. The real rows are presented once besides; aggregation stays
    weighted by the real count, which the caller keeps."""
    row_labels = np.asarray(row_labels)
    chosen, by_class = [], {}
    for c in sorted(int(a) for a in arriving):
        pool = np.flatnonzero(row_labels == c)
        want = extras_for(len(pool))
        if want and len(pool):
            chosen.append(pool[rng.choice(len(pool), size=want, replace=True)])
            by_class[c] = int(want)
    return (np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)), by_class
