"""
Label-free routing and drift statistics for the oracle-free detector.

Two things live here.

1. ``route_predictions``: the decision rule that turns softmax output into a
   predicted neuron. With rejection disabled it is plain argmax. With rejection
   enabled, a sample whose top probability falls below ``threshold`` is routed to
   the "other" neuron instead of to its argmax class. The "other" neuron itself receives no positive
   training examples under ``training.unlabelled_policy: exclude``, so this rule
   is the only way traffic reaches it.

2. ``DistributionShiftMonitor``: a diagnostic that compares each round's Layer 2
   traffic against the baseline period, on the raw input features and on the
   penultimate-layer activations, without reference to any output neuron or
   label. Its output is logged and does not feed the trigger.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

DEFAULT_SWEEP = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def route_predictions(probs: np.ndarray, other_idx: int, enabled: bool, threshold: float) -> np.ndarray:
    """Return predicted neuron indices under the configured decision rule."""
    predicted = np.argmax(probs, axis=1)
    if not enabled:
        return predicted
    max_prob = np.max(probs, axis=1)
    predicted = predicted.copy()
    predicted[max_prob < threshold] = other_idx
    return predicted


def rejection_sweep(probs: np.ndarray, taus: Tuple[float, ...] = DEFAULT_SWEEP) -> Dict[float, float]:
    """Fraction of samples whose top probability falls below each threshold."""
    max_prob = np.max(probs, axis=1)
    return {tau: float(np.mean(max_prob < tau)) for tau in taus}


def rejection_sweep_by_class(probs: np.ndarray, labels: np.ndarray,
                             taus: Tuple[float, ...] = DEFAULT_SWEEP) -> Dict[int, Dict[float, float]]:
    """Per-true-label version of ``rejection_sweep``. Research logging only: it reads labels."""
    max_prob = np.max(probs, axis=1)
    out = {}
    for label in np.unique(labels):
        mask = labels == label
        out[int(label)] = {tau: float(np.mean(max_prob[mask] < tau)) for tau in taus}
    return out


def prediction_entropy(probs: np.ndarray) -> float:
    eps = 1e-8
    p = np.clip(probs, eps, 1.0 - eps)
    return float(np.mean(-np.sum(p * np.log(p), axis=1)))


class DistributionShiftMonitor:
    """
    Standardised mean shift of the round's traffic against the baseline period.

    For a matrix of observations (features or activations), the round statistic is
        mean_j |mu_t,j - mu_b,j| / (sigma_b,j + eps)
    where the baseline mean and standard deviation are accumulated over rounds
    1 to baseline_rounds - 1, the same rounds the anomaly detector uses.
    The maximum over dimensions is reported alongside the mean.
    """

    def __init__(self, baseline_rounds: int, sample_size: int = 100_000, seed: int = 0,
                 sigma_floor: float = 0.05):
        self.baseline_rounds = baseline_rounds
        self.sample_size = sample_size
        self.sigma_floor = sigma_floor
        self.rng = np.random.default_rng(seed)
        self._baseline: Dict[str, Dict[str, list]] = {}
        self._frozen: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def subsample(self, n: int) -> np.ndarray:
        if n <= self.sample_size:
            return np.arange(n)
        return self.rng.choice(n, size=self.sample_size, replace=False)

    def observe(self, key: str, X: np.ndarray, server_round: int) -> Optional[Dict[str, float]]:
        """Accumulate during baseline, report shift afterwards. Returns None while accumulating."""
        X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        mu = X.mean(axis=0)
        sigma = X.std(axis=0)

        if 0 < server_round < self.baseline_rounds:
            store = self._baseline.setdefault(key, {"mu": [], "sigma": []})
            store["mu"].append(mu)
            store["sigma"].append(sigma)
            return None

        if key not in self._frozen:
            store = self._baseline.get(key)
            if not store:
                return None
            self._frozen[key] = (np.mean(store["mu"], axis=0), np.mean(store["sigma"], axis=0))

        mu_b, sigma_b = self._frozen[key]
        # Floor the baseline sigma. Inputs are standardised, so a dimension that is
        # nearly constant in baseline traffic (sigma ~ 0) would otherwise turn any
        # movement into thousands of "standard deviations" and swamp the mean.
        z = np.abs(mu - mu_b) / np.maximum(sigma_b, self.sigma_floor)
        return {"mean_shift": float(np.mean(z)), "max_shift": float(np.max(z)),
                "n_over_3": int(np.sum(z > 3.0))}


def penultimate_activations(model: tf.keras.Model, X: np.ndarray, batch_size: int = 4096) -> Optional[np.ndarray]:
    """Activations of the layer before the output layer, or None if the model cannot be split."""
    try:
        feature_model = tf.keras.Model(inputs=model.inputs, outputs=model.layers[-2].output)
        return feature_model.predict(X, batch_size=batch_size, verbose=0)
    except Exception:
        return None
