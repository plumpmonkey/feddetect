"""
Memory optimisation utilities for federated learning system.
"""

import gc
import logging
import psutil
import tensorflow as tf
import numpy as np
from functools import wraps
from typing import Any, Callable

def get_memory_usage() -> dict:
    """Get current memory usage statistics."""
    process = psutil.Process()
    memory_info = process.memory_info()
    
    return {
        'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size in MB
        'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size in MB
        'percent': process.memory_percent(),
        'available_mb': psutil.virtual_memory().available / 1024 / 1024
    }

def log_memory_usage(logger: logging.Logger, context: str = ""):
    """Log current memory usage."""
    memory = get_memory_usage()
    logger.info(f"Memory usage {context}: RSS={memory['rss_mb']:.1f}MB, "
                f"VMS={memory['vms_mb']:.1f}MB, "
                f"Percent={memory['percent']:.1f}%, "
                f"Available={memory['available_mb']:.1f}MB")

def memory_efficient_cleanup():
    """Perform comprehensive memory cleanup."""
    # Clear TensorFlow session
    tf.keras.backend.clear_session()
    
    # Force garbage collection
    gc.collect()
    
    # Clear any remaining TensorFlow graphs
    tf.compat.v1.reset_default_graph()

def monitor_memory(func: Callable) -> Callable:
    """Decorator to monitor memory usage of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        
        # Log memory before
        log_memory_usage(logger, f"before {func.__name__}")
        
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            # Log memory after and cleanup
            log_memory_usage(logger, f"after {func.__name__}")
            memory_efficient_cleanup()
    
    return wrapper

def optimize_tensorflow_memory():
    """Configure TensorFlow for memory-efficient usage."""
    try:
        # Enable memory growth for GPUs
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                
        # Set memory limit if needed (uncomment and adjust as needed)
        # tf.config.experimental.set_memory_limit(gpus[0], 4096)  # 4GB limit
        
        # Configure mixed precision for memory efficiency
        tf.config.optimizer.set_experimental_options({'auto_mixed_precision': True})
        
    except Exception as e:
        logging.getLogger(__name__).warning(f"Could not optimize TensorFlow memory: {e}")

def efficient_dataset_count(dataset: tf.data.Dataset) -> int:
    """Count dataset elements efficiently without materializing."""
    try:
        # Use cardinality first (fastest if available)
        cardinality = tf.data.experimental.cardinality(dataset)
        if cardinality != tf.data.experimental.UNKNOWN_CARDINALITY:
            return cardinality.numpy()
        
        # Fallback to reduce operation
        return dataset.reduce(0, lambda state, _: state + 1).numpy()
    except Exception:
        # Ultimate fallback - materialise and count (least efficient)
        count = 0
        for _ in dataset:
            count += 1
        return count

def create_memory_efficient_pipeline(dataset: tf.data.Dataset, 
                                   batch_size: int = 32,
                                   prefetch_buffer: int = None,
                                   num_parallel_calls: int = None) -> tf.data.Dataset:
    """Create a memory-efficient data pipeline."""
    if prefetch_buffer is None:
        prefetch_buffer = tf.data.AUTOTUNE
    
    if num_parallel_calls is None:
        num_parallel_calls = tf.data.AUTOTUNE
    
    return (dataset
            .batch(batch_size, drop_remainder=False)
            .prefetch(prefetch_buffer))

class MemoryMonitor:
    """Context manager for monitoring memory usage."""
    
    def __init__(self, context: str, logger: logging.Logger = None):
        self.context = context
        self.logger = logger or logging.getLogger(__name__)
        self.start_memory = None
    
    def __enter__(self):
        self.start_memory = get_memory_usage()
        log_memory_usage(self.logger, f"start of {self.context}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_memory = get_memory_usage()
        memory_diff = end_memory['rss_mb'] - self.start_memory['rss_mb']
        
        self.logger.info(f"Memory change during {self.context}: "
                        f"{memory_diff:+.1f}MB (RSS)")
        
        log_memory_usage(self.logger, f"end of {self.context}")
        
        # Cleanup
        memory_efficient_cleanup()

# optimize_tensorflow_memory() is not called on import.
