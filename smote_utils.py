"""
SMOTE Utilities for Federated Learning with Concept Drift

This module provides SMOTE (Synthetic Minority Over-sampling Technique) functionality
for balancing class distributions in federated learning clients.

Behaviour:
1. SMOTE is applied POST-DISCOVERY only - after threats are confirmed and have class labels
2. SMOTE operates on confirmed classes only - cannot synthesise unknown threat samples
3. Applied locally per-client to maintain federated learning privacy guarantees

Usage:
    from smote_utils import apply_smote_to_numpy, SMOTEConfig

    config = SMOTEConfig(enabled=True, strategy='auto')
    X_balanced, y_balanced = apply_smote_to_numpy(X, y, config, confirmed_classes=[0, 1, 2],
                                                  target_classes=[2])
"""

import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Union, Tuple
from collections import Counter

logger = logging.getLogger('smote')


@dataclass
class SMOTEConfig:
    """Configuration for SMOTE balancing."""
    enabled: bool = False
    mode: str = 'post_discovery'  # 'preprocess' or 'post_discovery'
    strategy: str = 'auto'  # 'auto', 'minority', 'not majority', 'all', or dict
    k_neighbors: int = 5
    random_state: int = 42
    max_ratio: float = 3.0  # Maximum upsampling ratio (He and Garcia, 2009, recommend 2-5x)
    
    @classmethod
    def from_dict(cls, config_dict: Optional[Dict]) -> 'SMOTEConfig':
        """Create SMOTEConfig from a dictionary (e.g., from YAML config)."""
        if config_dict is None:
            return cls()
        return cls(
            enabled=config_dict.get('enabled', False),
            mode=config_dict.get('mode', 'post_discovery'),
            strategy=config_dict.get('strategy', 'auto'),
            k_neighbors=config_dict.get('k_neighbors', 5),
            random_state=config_dict.get('random_state', 42),
            max_ratio=config_dict.get('max_ratio', 3.0)
        )


@dataclass
class ClassWeightingConfig:
    """Configuration for class weighting (alternative to SMOTE).
    
    Class weighting adjusts the loss function to penalise minority class
    misclassifications more heavily, without generating synthetic samples.
    
    NOTE: Only applied POST-DISCOVERY (same as SMOTE) - can't balance unknown classes!
    """
    enabled: bool = False
    strategy: str = 'balanced'  # 'balanced' or 'sqrt_balanced'
    
    @classmethod
    def from_dict(cls, config_dict: Optional[Dict]) -> 'ClassWeightingConfig':
        """Create ClassWeightingConfig from a dictionary (e.g., from YAML config)."""
        if config_dict is None:
            return cls()
        return cls(
            enabled=config_dict.get('enabled', False),
            strategy=config_dict.get('strategy', 'balanced')
        )


def compute_class_weights(
    y: np.ndarray, 
    config: ClassWeightingConfig,
    log: Optional[logging.Logger] = None
) -> Dict[int, float]:
    """
    Compute class weights for weighted loss during training.
    
    Weights are inversely proportional to class frequency, so minority classes
    get higher weights and majority classes get lower weights.
    
    Args:
        y: Label array (numpy array of class indices)
        config: ClassWeightingConfig with strategy settings
        log: Optional logger for debug output
        
    Returns:
        Dictionary mapping class index to weight (for use with model.fit class_weight)
    """
    if log is None:
        log = logger
    
    if not config.enabled:
        return {}
    
    class_counts = Counter(y)
    n_samples = len(y)
    n_classes = len(class_counts)
    
    if n_classes == 0:
        log.warning("No classes found in labels, returning empty weights")
        return {}
    
    class_weights = {}
    
    if config.strategy == 'balanced':
        # Balanced: weight = n_samples / (n_classes * n_samples_per_class)
        # Same as sklearn's compute_class_weight('balanced', ...)
        for cls, count in class_counts.items():
            class_weights[int(cls)] = n_samples / (n_classes * count)
    
    elif config.strategy == 'sqrt_balanced':
        # Sqrt balanced: less aggressive weighting
        for cls, count in class_counts.items():
            class_weights[int(cls)] = np.sqrt(n_samples / (n_classes * count))
    
    else:
        log.warning(f"Unknown class weighting strategy '{config.strategy}', using balanced")
        for cls, count in class_counts.items():
            class_weights[int(cls)] = n_samples / (n_classes * count)
    
    # Log the computed weights
    log.info(f"Class weighting ({config.strategy}):")
    for cls in sorted(class_weights.keys()):
        weight = class_weights[cls]
        count = class_counts.get(cls, 0)
        log.info(f"  Class {cls}: count={count}, weight={weight:.4f}")
    
    return class_weights


def check_smote_applicable(y: np.ndarray, k_neighbors: int = 5) -> Tuple[bool, str]:
    """
    Check if SMOTE can be applied to the given labels.
    
    SMOTE requires:
    1. At least 2 classes
    2. Each class has at least k_neighbors + 1 samples
    
    Args:
        y: Label array
        k_neighbors: Number of neighbours for SMOTE
        
    Returns:
        Tuple of (is_applicable, reason_message)
    """
    class_counts = Counter(y)
    n_classes = len(class_counts)
    
    if n_classes < 2:
        return False, f"SMOTE requires at least 2 classes, found {n_classes}"
    
    min_samples = min(class_counts.values())
    min_required = k_neighbors + 1
    
    if min_samples < min_required:
        return False, f"SMOTE requires at least {min_required} samples per class, minimum found: {min_samples}"
    
    return True, "SMOTE applicable"


def apply_smote_to_numpy(
    X: np.ndarray, 
    y: np.ndarray, 
    config: SMOTEConfig,
    confirmed_classes: Optional[List[int]] = None,
    target_classes: Optional[List[int]] = None,
    client_logger: Optional[logging.Logger] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply targeted SMOTE to numpy arrays with median-capped upsampling.
    
    POST-DISCOVERY SMOTE STRATEGY:
    - Only upsample newly discovered classes (target_classes)
    - Upsample to MEDIAN class size (not maximum) to avoid distribution reversal
    - If new class already exceeds median, skip SMOTE for that class
    
    As a result it:
    1. Maintains realistic class distribution (doesn't reverse natural imbalance)
    2. Only assists learning for newly discovered threats
    3. Preserves existing class representations
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Label array (n_samples,)
        config: SMOTE configuration
        confirmed_classes: All known class IDs (for filtering data)
        target_classes: Specific classes to upsample (newly discovered only)
        client_logger: Client logger for proper logging (optional)
        
    Returns:
        Tuple of (X_resampled, y_resampled)
    """
    # Use client logger if provided, otherwise use module logger
    log = client_logger if client_logger else logger
    
    if not config.enabled:
        return X, y
    
    # Filter to confirmed classes only
    if confirmed_classes is not None and len(confirmed_classes) > 0:
        mask = np.isin(y, confirmed_classes)
        X_filtered = X[mask]
        y_filtered = y[mask]
        
        if len(X_filtered) == 0:
            log.warning("No samples found for confirmed classes, skipping SMOTE")
            return X, y
    else:
        X_filtered = X
        y_filtered = y
    
    # Check if SMOTE is applicable
    class_counts = Counter(y_filtered)
    n_classes = len(class_counts)
    
    if n_classes < 2:
        log.info(f"SMOTE skipped: only {n_classes} class(es) present")
        return X_filtered, y_filtered
    
    # Calculate MEDIAN class count for capped upsampling
    # Using median instead of max prevents distribution reversal
    sorted_counts = sorted(class_counts.values())
    median_count = sorted_counts[len(sorted_counts) // 2]
    max_count = max(class_counts.values())
    
    log.info(f"SMOTE class distribution analysis:")
    log.info(f"  Current distribution: {dict(class_counts)}")
    log.info(f"  Max class count: {max_count}, Median class count: {median_count}")
    
    # Determine which classes to upsample
    if target_classes is not None and len(target_classes) > 0:
        # TARGETED SMOTE: Only upsample newly discovered classes
        classes_to_upsample = [c for c in target_classes if c in class_counts]
        log.info(f"  Targeted SMOTE: Only upsampling NEW classes: {classes_to_upsample}")
    else:
        # POST-DISCOVERY MODE: No new classes to target = skip SMOTE
        # Existing classes, including minority classes such as Benign, are not upsampled
        log.info(f"  No new classes to target - skipping SMOTE (post-discovery mode)")
        return X_filtered, y_filtered
    
    if len(classes_to_upsample) == 0:
        log.info("SMOTE skipped: no classes need upsampling (new classes already at/above median)")
        return X_filtered, y_filtered
    
    # Build custom sampling strategy: upsample target classes to median (with ratio cap)
    sampling_strategy = {}
    for cls in classes_to_upsample:
        current_count = class_counts[cls]
        if current_count < median_count:
            # Calculate target with ratio cap (He and Garcia, 2009)
            # This prevents excessive upsampling that can overwhelm existing minorities
            max_allowed = int(current_count * config.max_ratio)
            target_count = min(median_count, max_allowed)
            
            if target_count > current_count:
                sampling_strategy[cls] = target_count
                if target_count < median_count:
                    log.info(f"  Class {cls}: {current_count} → {target_count} (RATIO CAPPED at {config.max_ratio}x, median was {median_count})")
                else:
                    log.info(f"  Class {cls}: {current_count} → {target_count} (upsample to median)")
            else:
                log.info(f"  Class {cls}: {current_count} skipped (ratio cap {config.max_ratio}x = {max_allowed} <= current)")
        else:
            log.info(f"  Class {cls}: {current_count} already >= median {median_count}, skipping")
    
    if len(sampling_strategy) == 0:
        log.info("SMOTE skipped: no classes below median threshold")
        return X_filtered, y_filtered
    
    # Adaptive k_neighbors: reduce if not enough samples
    min_samples = min(class_counts[c] for c in sampling_strategy.keys())
    effective_k = min(config.k_neighbors, min_samples - 1)
    if effective_k < 1:
        log.warning(f"SMOTE skipped: minimum target class has only {min_samples} sample(s)")
        return X_filtered, y_filtered
    
    if effective_k < config.k_neighbors:
        log.info(f"SMOTE: Reduced k_neighbors from {config.k_neighbors} to {effective_k} due to small class size")
    
    try:
        from imblearn.combine import SMOTETomek
        from imblearn.over_sampling import SMOTE
        
        # Use SMOTETomek: SMOTE + Tomek links removal
        # This removes synthetic samples that create class overlap (Tomek links)
        # Reference: Batista, Prati and Monard (2004), "A study of the behavior of several
        # methods for balancing machine learning training data"
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=effective_k,
            random_state=config.random_state
        )
        
        # SMOTETomek combines SMOTE with Tomek link removal
        # Tomek links are pairs of samples from different classes that are 
        # each other's nearest neighbours - removing them cleans decision boundaries
        smote_tomek = SMOTETomek(
            smote=smote,
            random_state=config.random_state
        )
        
        X_resampled, y_resampled = smote_tomek.fit_resample(X_filtered, y_filtered)
        
        # Log balancing results
        resampled_counts = Counter(y_resampled)
        samples_added = len(y_resampled) - len(y_filtered)
        
        log.info(f"SMOTETomek applied successfully (targeted median-capped + Tomek links removal):")
        log.info(f"  Original distribution: {dict(class_counts)}")
        log.info(f"  Resampled distribution: {dict(resampled_counts)}")
        log.info(f"  Net samples change: {samples_added}")
        log.info(f"  Strategy used: {sampling_strategy}")
        
        return X_resampled, y_resampled
        
    except ImportError:
        log.error("imbalanced-learn not installed. Run: pip install imbalanced-learn")
        return X_filtered, y_filtered
    except Exception as e:
        log.error(f"SMOTE failed: {e}")
        return X_filtered, y_filtered


def apply_smote_to_tf_dataset(
    dataset,  # tf.data.Dataset
    config: SMOTEConfig,
    confirmed_classes: Optional[List[int]] = None,
    feature_dim: int = 46
) -> 'tf.data.Dataset':
    """
    Apply SMOTE to a TensorFlow dataset.
    
    This function:
    1. Extracts numpy arrays from the TF dataset
    2. Applies SMOTE
    3. Converts back to TF dataset
    
    Args:
        dataset: TensorFlow dataset of (features, labels) tuples
        config: SMOTE configuration
        confirmed_classes: List of confirmed class IDs
        feature_dim: Number of features (for reshaping)
        
    Returns:
        Balanced TensorFlow dataset
    """
    import tensorflow as tf
    
    if not config.enabled:
        return dataset
    
    try:
        # Extract data from TF dataset
        X_list = []
        y_list = []
        
        for features, labels in dataset.unbatch():
            X_list.append(features.numpy())
            y_list.append(labels.numpy())
        
        if len(X_list) == 0:
            logger.warning("Empty dataset, skipping SMOTE")
            return dataset
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        # Handle one-hot encoded labels
        if len(y.shape) > 1:
            y = np.argmax(y, axis=1)
        
        # Apply SMOTE
        X_resampled, y_resampled = apply_smote_to_numpy(X, y, config, confirmed_classes)
        
        # Convert back to TF dataset
        resampled_dataset = tf.data.Dataset.from_tensor_slices((X_resampled, y_resampled))
        
        return resampled_dataset
        
    except Exception as e:
        logger.error(f"Failed to apply SMOTE to TF dataset: {e}")
        return dataset


def get_class_distribution(y: np.ndarray) -> Dict[int, int]:
    """Get class distribution as a dictionary."""
    return dict(Counter(y))


def calculate_imbalance_ratio(y: np.ndarray) -> float:
    """
    Calculate the imbalance ratio (max_class / min_class).
    
    A ratio of 1.0 means perfectly balanced.
    Higher ratios indicate more imbalance.
    """
    counts = Counter(y)
    if len(counts) < 2:
        return 1.0
    max_count = max(counts.values())
    min_count = min(counts.values())
    return max_count / min_count if min_count > 0 else float('inf')


def log_smote_decision(
    server_round: int,
    client_id: str,
    confirmed_classes: List[int],
    previous_confirmed: List[int],
    smote_applied: bool,
    reason: str,
    client_logger: logging.Logger
):
    """Log SMOTE application decision to client log and console.
    
    All SMOTE logging goes through the client logger to keep related
    activity (training + SMOTE) together in client-X.log files.
    """
    new_classes = set(confirmed_classes) - set(previous_confirmed)
    status = "APPLIED" if smote_applied else "SKIPPED"
    message = (
        f"SMOTE {status} - {reason}. "
        f"Confirmed classes: {confirmed_classes}, New: {list(new_classes)}"
    )
    
    # Log to client logger (goes to client-X.log)
    client_logger.info(f"Round {server_round}: {message}")
    
    # Also print to console for real-time visibility
    from includes.colours import Colours
    color = Colours.GREEN.value if smote_applied else Colours.YELLOW.value
    print(f"{color}[SMOTE] Round {server_round} Client {client_id}: {status} - {reason}{Colours.NORMAL.value}")


def preprocess_dataset_with_smote(
    X: np.ndarray,
    y: np.ndarray,
    config: SMOTEConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to balance the ENTIRE dataset before training begins.
    
    Resamples the whole dataset once, before the first round.
    Used as a comparison against post-discovery SMOTE.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Label array (n_samples,)
        config: SMOTE configuration
        
    Returns:
        Tuple of (X_balanced, y_balanced)
    """
    if not config.enabled or config.mode != 'preprocess':
        return X, y
    
    logger.info("=" * 60)
    logger.info("SMOTE PREPROCESSING MODE (Traditional Approach)")
    logger.info("Balancing entire dataset BEFORE training begins")
    logger.info("NOTE: This eliminates rare class detection challenge!")
    logger.info("=" * 60)
    
    # Log original distribution
    original_counts = Counter(y)
    logger.info(f"Original class distribution: {dict(original_counts)}")
    
    # Calculate imbalance ratio
    max_count = max(original_counts.values())
    min_count = min(original_counts.values())
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    logger.info(f"Original imbalance ratio: {imbalance_ratio:.1f}:1")
    
    # Check if SMOTE is applicable
    n_classes = len(original_counts)
    if n_classes < 2:
        logger.warning(f"SMOTE preprocessing skipped: only {n_classes} class(es)")
        return X, y
    
    min_samples = min(original_counts.values())
    effective_k = min(config.k_neighbors, min_samples - 1)
    
    if effective_k < 1:
        logger.warning(f"SMOTE preprocessing skipped: minimum class has only {min_samples} sample(s)")
        return X, y
    
    if effective_k < config.k_neighbors:
        logger.info(f"Reduced k_neighbors from {config.k_neighbors} to {effective_k}")
    
    try:
        from imblearn.over_sampling import SMOTE
        
        # Convert strategy to appropriate format for multi-class
        # For multi-class, float strategy must be converted to dict
        if isinstance(config.strategy, (int, float)) and not isinstance(config.strategy, bool):
            # config.strategy is a ratio (e.g., 0.3 means upsample minorities to 30% of majority)
            ratio = float(config.strategy)
            max_class = max(original_counts.keys(), key=lambda k: original_counts[k])
            max_count = original_counts[max_class]
            target_per_class = int(max_count * ratio)
            
            sampling_strategy = {}
            for cls, count in original_counts.items():
                if count < target_per_class:
                    sampling_strategy[cls] = target_per_class
            
            logger.info(f"Converted ratio {ratio} to dict strategy: upsampling {len(sampling_strategy)} classes to {target_per_class} samples")
            
            if not sampling_strategy:
                logger.info("No classes need upsampling (all already above target)")
                return X, y
        else:
            # Use string strategy directly ('auto', 'minority', etc.)
            sampling_strategy = config.strategy
        
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=effective_k,
            random_state=config.random_state
        )
        
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # Log balanced distribution
        resampled_counts = Counter(y_resampled)
        new_max = max(resampled_counts.values())
        new_min = min(resampled_counts.values())
        new_ratio = new_max / new_min if new_min > 0 else float('inf')
        
        logger.info(f"Balanced class distribution: {dict(resampled_counts)}")
        logger.info(f"New imbalance ratio: {new_ratio:.1f}:1")
        logger.info(f"Samples added: {len(y_resampled) - len(y)} ({len(y)} → {len(y_resampled)})")
        logger.info("=" * 60)
        
        return X_resampled, y_resampled
        
    except ImportError:
        logger.error("imbalanced-learn not installed. Run: pip install imbalanced-learn")
        return X, y
    except Exception as e:
        logger.error(f"SMOTE preprocessing failed: {e}")
        return X, y
