"""TensorFlow set-up and the ordinary training order shared by the runners."""
import os

import numpy as np


def configure_tf():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.set_visible_devices([], 'GPU')
    except RuntimeError:
        pass  # TensorFlow was already initialised in this process.
    return tf


def ordinary_order(n, seed):
    """The row order of the production tf.data shuffle, including its 100,000-element buffer.

    Batching before reading the ordinals only speeds up the read; training still batches
    at 32.
    """
    import tensorflow as tf
    tf.random.set_seed(seed)
    ds = tf.data.Dataset.from_tensor_slices(np.arange(n, dtype=np.int64))
    ds = ds.shuffle(min(n, 100000), seed=seed).batch(8192)
    return np.concatenate(list(ds.as_numpy_iterator()))
