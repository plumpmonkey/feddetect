"""
Feature Selection Utilities for CICIoT2023 Dataset

Provides configurable feature selection based on importance analysis. A ranking
can be read from a CSV with a Feature column and an Importance_RF or Importance_XGB
column.

Usage:
    from feature_selection import get_selected_features, apply_feature_selection
"""

import os
import logging
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
from omegaconf import DictConfig

from includes.mapping import X_columns

logger = logging.getLogger(__name__)


# Default feature importance ranking from Random Forest analysis
DEFAULT_IMPORTANCE_RANKING = [
    'Rate', 'Srate', 'Drate', 'flow_duration', 'Duration',
    'Header_Length', 'Tot sum', 'Tot size', 'AVG', 'Std',
    'Max', 'Min', 'Number', 'IAT', 'Weight',
    'Magnitue', 'Radius', 'Covariance', 'Variance',
    'syn_flag_number', 'ack_flag_number', 'psh_flag_number',
    'rst_flag_number', 'fin_flag_number', 'syn_count', 'ack_count',
    'fin_count', 'rst_count', 'urg_count',
    'TCP', 'UDP', 'Protocol Type',
    'HTTP', 'HTTPS', 'DNS', 'SSH', 'ICMP', 'ARP',
    'Telnet', 'SMTP', 'IRC', 'DHCP', 'IPv', 'LLC',
    'ece_flag_number', 'cwr_flag_number'
]


def get_importance_ranking(importance_file: Optional[str] = None) -> List[str]:
    """
    Get feature importance ranking from file or use default.
    
    Args:
        importance_file: Path to a feature importance CSV
    
    Returns:
        List of feature names ordered by importance (most important first)
    """
    if importance_file and os.path.exists(importance_file):
        logger.info(f"Loading feature importance from {importance_file}")
        df = pd.read_csv(importance_file)
        
        # Use RF importance if available, otherwise XGB
        if 'Importance_RF' in df.columns:
            df = df.sort_values('Importance_RF', ascending=False)
        elif 'Importance_XGB' in df.columns:
            df = df.sort_values('Importance_XGB', ascending=False)
        
        return df['Feature'].tolist()
    
    logger.info("Using default feature importance ranking")
    return DEFAULT_IMPORTANCE_RANKING


def get_selected_features(config: DictConfig,
                          importance_file: Optional[str] = None) -> List[str]:
    """
    Get list of selected features based on configuration.
    
    Args:
        config: Hydra configuration with feature_selection section
        importance_file: Optional path to importance CSV
    
    Returns:
        List of selected feature names
    """
    # Check if feature selection is enabled
    if not hasattr(config, 'feature_selection') or not config.feature_selection.enabled:
        logger.info("Feature selection disabled, using all 46 features")
        return X_columns
    
    fs_config = config.feature_selection
    method = fs_config.method
    
    if method == 'importance':
        top_k = fs_config.top_k
        ranking = get_importance_ranking(importance_file)
        
        # Never select more features than are available
        top_k = min(top_k, len(ranking), len(X_columns))
        
        selected = ranking[:top_k]
        
        # Validate all selected features exist
        selected = [f for f in selected if f in X_columns]
        
        logger.info(f"Feature selection: top {len(selected)} features by importance")
        return selected
    
    elif method == 'manual':
        if fs_config.selected_features is None:
            logger.warning("Manual feature selection with no features specified, using all")
            return X_columns
        
        selected = list(fs_config.selected_features)
        
        # Validate all selected features exist
        valid = [f for f in selected if f in X_columns]
        invalid = [f for f in selected if f not in X_columns]
        
        if invalid:
            logger.warning(f"Invalid feature names ignored: {invalid}")
        
        logger.info(f"Manual feature selection: {len(valid)} features")
        return valid
    
    else:
        logger.warning(f"Unknown feature selection method '{method}', using all features")
        return X_columns


def apply_feature_selection(df: pd.DataFrame,
                            selected_features: List[str]) -> pd.DataFrame:
    """
    Apply feature selection to a DataFrame.
    
    Args:
        df: DataFrame with all features
        selected_features: List of features to keep
    
    Returns:
        DataFrame with only selected features and label column
    """
    # Ensure label column is preserved
    columns_to_keep = selected_features.copy()
    if 'label' in df.columns and 'label' not in columns_to_keep:
        columns_to_keep.append('label')
    
    # Validate columns exist
    missing = [c for c in columns_to_keep if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in DataFrame: {missing}")
    
    return df[columns_to_keep]


def get_feature_indices(selected_features: List[str]) -> List[int]:
    """
    Get indices of selected features in the original X_columns order.
    
    Args:
        selected_features: List of selected feature names
    
    Returns:
        List of indices into X_columns
    """
    return [X_columns.index(f) for f in selected_features if f in X_columns]


def validate_feature_selection(selected_features: List[str],
                               min_features: int = 10) -> bool:
    """
    Validate feature selection configuration.
    
    Args:
        selected_features: List of selected feature names
        min_features: Minimum required features
    
    Returns:
        True if valid, raises ValueError otherwise
    """
    if len(selected_features) < min_features:
        raise ValueError(
            f"Feature selection requires at least {min_features} features, "
            f"got {len(selected_features)}"
        )
    
    # Check for critical feature categories
    rate_features = ['Rate', 'Srate', 'Drate']
    has_rate = any(f in selected_features for f in rate_features)
    
    flag_features = ['syn_flag_number', 'ack_flag_number', 'rst_flag_number']
    has_flags = any(f in selected_features for f in flag_features)
    
    protocol_features = ['TCP', 'UDP', 'Protocol Type']
    has_protocol = any(f in selected_features for f in protocol_features)
    
    if not (has_rate and has_flags and has_protocol):
        logger.warning(
            "Selected features may be missing critical categories: "
            f"rate={has_rate}, flags={has_flags}, protocol={has_protocol}"
        )
    
    return True


class FeatureSelector:
    """
    Feature selector class for consistent feature selection across training/inference.
    """
    
    def __init__(self, config: DictConfig, importance_file: Optional[str] = None):
        """
        Initialise feature selector.
        
        Args:
            config: Hydra configuration
            importance_file: Optional path to importance CSV
        """
        self.config = config
        self.selected_features = get_selected_features(config, importance_file)
        self.num_features = len(self.selected_features)
        self.feature_indices = get_feature_indices(self.selected_features)
        
        # Validate
        if hasattr(config, 'feature_selection') and config.feature_selection.enabled:
            validate_feature_selection(self.selected_features)
        
        logger.info(f"FeatureSelector initialized with {self.num_features} features")
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Select features from input array.
        
        Args:
            X: Input array with shape (n_samples, 46)
        
        Returns:
            Array with shape (n_samples, num_selected_features)
        """
        if X.shape[1] == self.num_features:
            # Already transformed
            return X
        
        if X.shape[1] != len(X_columns):
            raise ValueError(
                f"Expected {len(X_columns)} features, got {X.shape[1]}"
            )
        
        return X[:, self.feature_indices]
    
    def transform_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Select features from DataFrame.
        
        Args:
            df: DataFrame with all features
        
        Returns:
            DataFrame with selected features
        """
        return apply_feature_selection(df, self.selected_features)
    
    def get_feature_names(self) -> List[str]:
        """Get list of selected feature names."""
        return self.selected_features.copy()


# Pre-defined feature sets for experiments
FEATURE_SETS = {
    # Top 30 by importance (default)
    'top30': DEFAULT_IMPORTANCE_RANKING[:30],
    
    # Top 20 (aggressive reduction)
    'top20': DEFAULT_IMPORTANCE_RANKING[:20],
    
    # Rate-focused (emphasize flow rate features)
    'rate_focused': [
        'Rate', 'Srate', 'Drate', 'flow_duration', 'Duration',
        'Header_Length', 'Tot sum', 'Tot size', 'AVG', 'Std',
        'Max', 'Min', 'Number', 'IAT', 'Weight',
        'syn_flag_number', 'ack_flag_number', 'TCP', 'UDP', 'Protocol Type'
    ],
    
    # Protocol-focused (emphasize protocol indicators)
    'protocol_focused': [
        'Protocol Type', 'TCP', 'UDP', 'HTTP', 'HTTPS', 'DNS', 'SSH', 'ICMP',
        'ARP', 'Telnet', 'SMTP', 'IRC', 'DHCP', 'IPv', 'LLC',
        'syn_flag_number', 'ack_flag_number', 'psh_flag_number',
        'Rate', 'Srate', 'Drate', 'flow_duration'
    ],
    
    # Minimal (core features only)
    'minimal': [
        'Rate', 'Srate', 'Drate', 'flow_duration',
        'syn_flag_number', 'ack_flag_number', 'rst_flag_number',
        'TCP', 'UDP', 'Tot sum', 'AVG', 'Number'
    ]
}


def get_feature_set(name: str) -> List[str]:
    """
    Get a pre-defined feature set by name.
    
    Args:
        name: Feature set name ('top30', 'top20', 'rate_focused', etc.)
    
    Returns:
        List of feature names
    """
    if name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{name}'. Available: {list(FEATURE_SETS.keys())}")
    
    return FEATURE_SETS[name].copy()
