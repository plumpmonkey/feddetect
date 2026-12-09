"""
Centralised RNG seeding.

`seed_everything()` seeds Python, NumPy and TensorFlow, including the Keras
initialisers; `get_rng()` returns a generator derived from the same seed for code
paths such as model expansion.

Call `seed_everything()` once per process. Flower runs each client in its own Ray
worker, so the main process seeding it, on its own, does not reach them: clients
seed themselves inside `client_fn`, offset by partition id so that clients are
deterministic without being identical to one another.

Determinism caveat: this pins initialisation, sampling and shuffling. Exact
bit-reproducibility additionally requires
`tf.config.experimental.enable_op_determinism()` (pass `deterministic_ops=True`), which serialises some multithreaded reductions and costs
wall-clock time. It is off by default.
"""

import logging
import os
import random as _python_random

import numpy as np

logger = logging.getLogger(__name__)

#: Set by :func:`seed_everything`; used by consumers that need their own generator.
_ACTIVE_SEED = None


def seed_everything(seed: int, offset: int = 0, deterministic_ops: bool = False) -> int:
    """Seed Python, NumPy and TensorFlow for the current process.

    Args:
        seed: Base seed, normally ``cfg.random_seed``.
        offset: Added to the base seed. Use the client/partition id so each worker
            is deterministic but draws a different stream from its peers.
        deterministic_ops: Also enable TensorFlow op determinism. Slower; only needed
            when bit-exact reproducibility is required.

    Returns:
        The effective seed that was applied.
    """
    global _ACTIVE_SEED

    effective = int(seed) + int(offset)

    os.environ["PYTHONHASHSEED"] = str(effective)
    _python_random.seed(effective)
    np.random.seed(effective)

    # Imported lazily: this module is also used by tooling that has no need for TF.
    import tensorflow as tf

    # Seeds python/numpy/tf together and, unlike tf.random.set_seed alone, also
    # covers the Keras initialisers.
    tf.keras.utils.set_random_seed(effective)

    if deterministic_ops:
        tf.config.experimental.enable_op_determinism()

    _ACTIVE_SEED = effective
    logger.info(
        "Seeded process: base=%s offset=%s effective=%s deterministic_ops=%s",
        seed, offset, effective, deterministic_ops,
    )
    return effective


def get_rng(salt: int = 0) -> np.random.Generator:
    """Return a NumPy Generator derived from the active seed.

    Prefer this over bare ``np.random.*`` calls in code paths that must be
    reproducible, such as model expansion. Falls back to entropy-based seeding with
    a warning if :func:`seed_everything` has not been called, so that library-style
    use does not silently break.
    """
    if _ACTIVE_SEED is None:
        logger.warning("get_rng() called before seed_everything(); results will not be reproducible")
        return np.random.default_rng()
    return np.random.default_rng(_ACTIVE_SEED + int(salt))
