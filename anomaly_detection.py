"""
Anomaly Detection Module for Concept Drift Detection in Federated Learning

This module implements various anomaly detection techniques to identify
when new classes (concept drift) are introduced to the federated learning system.
"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from collections import deque
import pickle
import os


@dataclass
class AnomalyMetrics:
    """Container for anomaly detection metrics"""
    round_number: int
    unknown_class_confidence: float  # Confidence on truly unknown classes
    known_class_confidence: float    # Confidence on known classes
    confidence_drop: float           # Drop in confidence from baseline
    accuracy_drop: float            # Drop in accuracy from baseline
    prediction_entropy: float       # Entropy of predictions
    anomaly_score: float            # Combined anomaly score
    is_anomaly: bool                # Whether this round is flagged as anomalous


class ConceptDriftDetector:
    """
    Detects concept drift by monitoring model performance on different data subsets.
    
    Tracks "other" class baseline behaviour for realistic threat detection.
    """
    
    def __init__(self, 
                 baseline_rounds: int = 3,
                 confidence_threshold: float = 0.15,
                 accuracy_threshold: float = 0.1,
                 entropy_threshold: float = 1.5,
                 anomaly_threshold: float = 0.6,
                 max_samples_per_evaluation: int = 2000,
                 max_batches_per_evaluation: int = 20,
                 other_volume_threshold: float = 0.3,
                 other_confidence_drop_threshold: float = 0.2,
                 min_other_volume_threshold: float = 0.001,
                 unknown_confidence_weight: float = 0.0):
        """
        Initialise the concept drift detector
        
        Args:
            baseline_rounds: Number of initial rounds to establish baseline
            confidence_threshold: Minimum drop in confidence to flag anomaly
            accuracy_threshold: Minimum drop in accuracy to flag anomaly  
            entropy_threshold: Maximum entropy to flag anomaly
            anomaly_threshold: Combined score threshold for anomaly detection
            max_samples_per_evaluation: Maximum samples to process per evaluation
            max_batches_per_evaluation: Maximum batches to process per evaluation
            other_volume_threshold: Minimum increase in "other" volume to flag anomaly
            other_confidence_drop_threshold: Minimum drop in "other" confidence to flag anomaly
            min_other_volume_threshold: Minimum "other" volume to consider meaningful (filters noise)
            unknown_confidence_weight: Weight on the unknown-class confidence component.
                This component is measured over samples whose true class the model has not
                learned, so it needs labels a deployment would not hold. It is 0.0 by
                default. The remaining weights are not renormalised, so the composite
                sums to 0.90 at the default.
        """
        self.unknown_confidence_weight = unknown_confidence_weight
        self.baseline_rounds = baseline_rounds
        self.confidence_threshold = confidence_threshold
        self.accuracy_threshold = accuracy_threshold
        self.entropy_threshold = entropy_threshold
        self.anomaly_threshold = anomaly_threshold
        self.max_samples_per_evaluation = max_samples_per_evaluation
        self.max_batches_per_evaluation = max_batches_per_evaluation
        self.other_volume_threshold = other_volume_threshold
        self.other_confidence_drop_threshold = other_confidence_drop_threshold
        self.min_other_volume_threshold = min_other_volume_threshold
        
        # Store historical metrics
        self.metrics_history: List[AnomalyMetrics] = []
        self.baseline_confidence = None
        self.baseline_accuracy = None
        
        # "Other" class baseline tracking for realistic threat discovery
        self.baseline_other_confidence = None
        self.baseline_other_volume = None
        
        # For tracking performance on different class subsets
        self.known_classes = set()
        
        self.logger = logging.getLogger('anomaly_detection')
        
    def update_known_classes(self, classes: List[int]):
        """Update the set of known classes"""
        self.known_classes = set(classes)
        self.logger.info(f"Updated known classes: {sorted(self.known_classes)}")
        
    def calculate_prediction_entropy(self, probabilities: np.ndarray) -> float:
        """Calculate the average entropy of predictions"""
        # Avoid log(0) by adding small epsilon
        epsilon = 1e-8
        probabilities = np.clip(probabilities, epsilon, 1.0 - epsilon)
        
        # Calculate entropy for each prediction
        entropies = -np.sum(probabilities * np.log(probabilities), axis=1)
        
        # Return average entropy
        return np.mean(entropies)
    
    def evaluate_on_subset(self, model, dataset, target_classes: List[int]) -> Tuple[float, float, float]:
        """
        Evaluate model performance on a subset of classes
        
        Returns:
            accuracy, average_confidence, entropy
        """
        if not target_classes:
            return 0.0, 0.0, 0.0
            
        all_probs = []
        all_true_labels = []
        all_pred_labels = []
        total_samples = 0
        
        # Use instance limits to prevent hanging
        batch_count = 0
        
        try:
            for batch_x, batch_y in dataset.take(self.max_batches_per_evaluation):
                # Stop at the sample limit
                if total_samples >= self.max_samples_per_evaluation:
                    break
                    
                # Filter for target classes
                batch_y_np = batch_y.numpy()
                mask = np.isin(batch_y_np, target_classes)
                
                if np.any(mask):
                    filtered_x = tf.boolean_mask(batch_x, mask)
                    filtered_y = tf.boolean_mask(batch_y, mask)
                    
                    if tf.size(filtered_x) > 0:
                        batch_size = tf.size(filtered_y).numpy()
                        
                        # Limit batch size if needed
                        if total_samples + batch_size > self.max_samples_per_evaluation:
                            remaining = self.max_samples_per_evaluation - total_samples
                            filtered_x = filtered_x[:remaining]
                            filtered_y = filtered_y[:remaining]
                            batch_size = remaining
                        
                        # Use model.__call__ instead of predict to avoid overhead
                        probs = model(filtered_x, training=False).numpy()
                        pred_labels = np.argmax(probs, axis=1)
                        
                        all_probs.append(probs)
                        all_true_labels.extend(filtered_y.numpy())
                        all_pred_labels.extend(pred_labels)
                        total_samples += batch_size
                
                batch_count += 1
                if (batch_count >= self.max_batches_per_evaluation or 
                    total_samples >= self.max_samples_per_evaluation):
                    self.logger.info(f"Stopped evaluation at {batch_count} batches, {total_samples} samples")
                    break
                    
        except Exception as e:
            self.logger.error(f"Error in evaluate_on_subset: {e}")
            return 0.0, 0.0, 0.0
        
        if not all_probs:
            return 0.0, 0.0, 0.0
            
        all_probs = np.vstack(all_probs)
        
        # Calculate metrics
        accuracy = accuracy_score(all_true_labels, all_pred_labels)
        avg_confidence = np.mean(np.max(all_probs, axis=1))
        entropy = self.calculate_prediction_entropy(all_probs)
        
        return accuracy, avg_confidence, entropy
    
    def detect_anomaly(self, 
                      model, 
                      test_dataset, 
                      server_round: int,
                      all_classes: List[int],
                      other_class_metrics: Optional[Dict[str, float]] = None,
                      known_class_metrics: Optional[Dict[str, float]] = None,
                      prediction_entropy: Optional[float] = None) -> AnomalyMetrics:
        """
        Main anomaly detection function.
        
        Accepts "other" class metrics from server evaluation for realistic threat 
        discovery based on "other" class behaviour changes.
        
        Args:
            model: The trained model
            test_dataset: Complete test dataset
            server_round: Current federated learning round
            all_classes: All possible classes in the dataset
            other_class_metrics: Optional dict with 'confidence', 'volume' for "other" class
            known_class_metrics: Optional dict with 'accuracy', 'confidence' for known classes (avoids re-evaluation)
            
        Returns:
            AnomalyMetrics object with detection results
        """
        
        # Separate known and unknown classes
        unknown_classes = [c for c in all_classes if c not in self.known_classes]
        known_classes = list(self.known_classes)
        
        self.logger.info(f"Round {server_round}: Known classes: {known_classes}")
        self.logger.info(f"Round {server_round}: Unknown classes: {unknown_classes}")
        
        # Evaluate on known classes
        if known_class_metrics:
            known_acc = known_class_metrics.get('accuracy', 0.0)
            known_conf = known_class_metrics.get('confidence', 0.0)
            self.logger.info(f"Round {server_round}: Using provided known class metrics - Acc: {known_acc:.4f}, Conf: {known_conf:.4f}")
        else:
            known_acc, known_conf, known_entropy = self.evaluate_on_subset(
                model, test_dataset, known_classes
            )
        
        # Evaluate on unknown classes (if any)
        unknown_conf = 0.0
        if unknown_classes:
            _, unknown_conf, _ = self.evaluate_on_subset(
                model, test_dataset, unknown_classes
            )
        
        # Calculate drops from baseline
        confidence_drop = 0.0
        accuracy_drop = 0.0
        
        if self.baseline_confidence is not None:
            confidence_drop = self.baseline_confidence - known_conf
            
        if self.baseline_accuracy is not None:
            accuracy_drop = self.baseline_accuracy - known_acc
        
        # Prediction entropy. The server passes the value computed over the Layer 2
        # traffic (the injection window). The fallback below samples the whole test
        # set, which includes classes that have not yet arrived, and is used only when
        # the caller does not supply the Layer 2 value.
        if prediction_entropy is not None:
            self.logger.info(f"Round {server_round}: Using Layer 2 prediction entropy: {prediction_entropy:.4f}")
        else:
            self.logger.info(f"Round {server_round}: Calculating prediction entropy on sampled test set...")
            sample_dataset = test_dataset.take(20)  # Only take 20 batches for entropy calculation
            try:
                all_probs = model(tf.concat([x for x, _ in sample_dataset], axis=0), training=False).numpy()
                prediction_entropy = self.calculate_prediction_entropy(all_probs)
            except Exception as e:
                self.logger.error(f"Error calculating prediction entropy: {e}")
                prediction_entropy = 0.0
        
        # Process "other" class metrics if provided for threat detection
        other_confidence = 0.0
        other_volume = 0.0
        new_threat_detected = False
        
        if other_class_metrics is not None:
            other_confidence = other_class_metrics.get('confidence', 0.0)
            other_volume = other_class_metrics.get('volume', 0.0)
            
            self.logger.info(f"Round {server_round}: 'Other' class metrics - confidence: {other_confidence:.4f}, volume: {other_volume:.4f}")
            
            # Update baseline during initial rounds (but skip Round 0 - model untrained)
            if server_round > 0 and server_round < self.baseline_rounds:
                self._update_other_class_baseline(other_confidence, other_volume)
                self.logger.info(f"Round {server_round}: Updating baseline (Round 0 skipped to avoid untrained model metrics)")
            elif server_round >= self.baseline_rounds:
                # Detect new threat signatures after baseline established
                new_threat_detected = self._detect_new_threat_signatures(
                    other_confidence, other_volume, server_round
                )
            else:
                # Round 0 - skip baseline update
                self.logger.info(f"Round {server_round}: Skipping baseline update (untrained model)")
        
        # Calculate combined anomaly score
        anomaly_score = self._calculate_anomaly_score(
            confidence_drop, accuracy_drop, prediction_entropy, unknown_conf,
            other_confidence, other_volume, new_threat_detected
        )
        
        # Determine if this is an anomaly
        is_anomaly = self._is_anomalous(
            server_round, confidence_drop, accuracy_drop, 
            prediction_entropy, anomaly_score, new_threat_detected
        )
        
        # Create metrics object
        metrics = AnomalyMetrics(
            round_number=server_round,
            unknown_class_confidence=unknown_conf,
            known_class_confidence=known_conf,
            confidence_drop=confidence_drop,
            accuracy_drop=accuracy_drop,
            prediction_entropy=prediction_entropy,
            anomaly_score=anomaly_score,
            is_anomaly=is_anomaly
        )
        
        # Update baseline if in baseline period (skip Round 0 - untrained model)
        if server_round > 0 and server_round < self.baseline_rounds:
            self._update_baseline(known_conf, known_acc)
            self.logger.info(f"Round {server_round}: Updated baseline - Acc: {self.baseline_accuracy:.4f}, Conf: {self.baseline_confidence:.4f}")
        
        # Store metrics
        self.metrics_history.append(metrics)
        
        # Log results
        self._log_detection_results(metrics)
        
        return metrics
    
    def _calculate_anomaly_score(self, 
                                confidence_drop: float, 
                                accuracy_drop: float,
                                entropy: float,
                                unknown_confidence: float,
                                other_confidence: float = 0.0,
                                other_volume: float = 0.0,
                                new_threat_detected: bool = False) -> float:
        """
        Calculate a combined anomaly score using multiple indicators.
        
        Incorporates "other" class signals for realistic threat detection,
        weighting confidence drops, accuracy drops, entropy, unknown class
        confidence, and new threat signatures.
        """
        
        # Normalise each component to [0, 1] range
        conf_score = min(max(confidence_drop / self.confidence_threshold, 0), 1)
        acc_score = min(max(accuracy_drop / self.accuracy_threshold, 0), 1)
        entropy_score = min(max(entropy / self.entropy_threshold, 0), 1)
        
        # Unknown confidence score (high confidence on unknown is suspicious)
        unknown_score = unknown_confidence if unknown_confidence > 0 else 0
        
        # "Other" class contribution to anomaly score
        # Require minimum volume threshold to avoid false positives from floating point noise
        # A few samples (< 0.1% by default) being predicted as "other" is not meaningful
        # This threshold is configurable via min_other_volume_threshold parameter
        
        other_score = 0.0
        if new_threat_detected:
            other_score = 1.0  # Strong signal - new threat signature detected
        elif self.baseline_other_volume is not None and other_volume > self.min_other_volume_threshold:
            # Calculate volume increase (normalised)
            volume_deviation = max(0, other_volume - self.baseline_other_volume) / self.other_volume_threshold
            
            # For confidence: high confidence on "other" is suspicious (potential new threat)
            # Both of these are detected:
            # 1. Confidence drop (baseline high → current low) = model becoming uncertain
            # 2. Confidence emergence (baseline low → current high) = new confident "other" predictions
            baseline_conf = self.baseline_other_confidence or 0.0
            if baseline_conf < 0.1:
                # Baseline near-zero: high current confidence indicates new threat emergence
                conf_signal = other_confidence if other_confidence > 0.5 else 0.0
            else:
                # Baseline established: look for confidence drop (model uncertainty)
                conf_signal = max(0, baseline_conf - other_confidence) / self.other_confidence_drop_threshold
            
            # Combine volume and confidence signals (max instead of average to catch either)
            other_score = min(max(volume_deviation, conf_signal), 1.0)
        elif other_volume > 0 and other_volume <= self.min_other_volume_threshold:
            # Log a skip when the volume is below the meaningful threshold
            self.logger.info(f"  - Other volume {other_volume:.6f} below minimum threshold {self.min_other_volume_threshold}, ignoring other_confidence")
        
        # Weighted combination of the components
        w_unk = self.unknown_confidence_weight
        anomaly_score = (0.25 * conf_score + 
                        0.25 * acc_score + 
                        0.15 * entropy_score + 
                        w_unk * unknown_score +
                        0.25 * other_score)  # 25% weight on "other" class behaviour
        
        # Log score breakdown for debugging
        self.logger.info(f"Anomaly Score Breakdown (Total: {anomaly_score:.4f}):")
        self.logger.info(f"  - Confidence Drop: {conf_score:.4f} (raw: {confidence_drop:.4f}) * 0.25")
        self.logger.info(f"  - Accuracy Drop: {acc_score:.4f} (raw: {accuracy_drop:.4f}) * 0.25")
        self.logger.info(f"  - Entropy: {entropy_score:.4f} (raw: {entropy:.4f}) * 0.15")
        self.logger.info(f"  - Unknown Conf: {unknown_score:.4f} (raw: {unknown_confidence:.4f}) * {w_unk:.2f}")
        self.logger.info(f"  - Other Score: {other_score:.4f} * 0.25")
        
        return anomaly_score
    
    def _is_anomalous(self, 
                     server_round: int,
                     confidence_drop: float, 
                     accuracy_drop: float,
                     entropy: float,
                     anomaly_score: float,
                     new_threat_detected: bool = False) -> bool:
        """
        Determine if current round shows anomalous behaviour.
        
        Considers new threat signature detection, confidence drops,
        accuracy drops, entropy increases, and combined anomaly score.
        Does not flag anomalies during baseline establishment.
        """
        
        # Don't flag anomalies during baseline establishment
        if server_round < self.baseline_rounds:
            return False
        
        # New threat signature is a strong anomaly signal
        if new_threat_detected:
            return True
        
        # Check individual thresholds
        confidence_anomaly = confidence_drop > self.confidence_threshold
        accuracy_anomaly = accuracy_drop > self.accuracy_threshold
        entropy_anomaly = entropy > self.entropy_threshold
        combined_anomaly = anomaly_score > self.anomaly_threshold
        
        # Flag as anomaly if multiple indicators or combined score exceeds threshold
        return combined_anomaly or (confidence_anomaly and accuracy_anomaly)
    
    def _update_baseline(self, confidence: float, accuracy: float):
        """Update baseline metrics during initial rounds"""
        if self.baseline_confidence is None:
            self.baseline_confidence = confidence
            self.baseline_accuracy = accuracy
        else:
            # Running average
            self.baseline_confidence = (self.baseline_confidence + confidence) / 2
            self.baseline_accuracy = (self.baseline_accuracy + accuracy) / 2
    
    def _update_other_class_baseline(self, other_confidence: float, other_volume: float):
        """
        Establish baseline for "other" class volume and confidence.
        
        Early rounds may have benign data misclassified as "other" - this is normal.
        The baseline is tracked so that significant deviations indicating new threat
        types can be detected.
        
        Args:
            other_confidence: Average confidence of predictions to "other" class
            other_volume: Percentage of predictions going to "other" class
        """
        if self.baseline_other_confidence is None:
            self.baseline_other_confidence = other_confidence
            self.baseline_other_volume = other_volume
            self.logger.info(f"Initialized 'other' class baseline - confidence: {other_confidence:.4f}, volume: {other_volume:.4f}")
        else:
            # Running average for baseline
            old_conf = self.baseline_other_confidence
            old_vol = self.baseline_other_volume
            self.baseline_other_confidence = (self.baseline_other_confidence + other_confidence) / 2
            self.baseline_other_volume = (self.baseline_other_volume + other_volume) / 2
            self.logger.info(f"Updated 'other' class baseline - confidence: {old_conf:.4f} -> {self.baseline_other_confidence:.4f}, volume: {old_vol:.4f} -> {self.baseline_other_volume:.4f}")
    
    def _detect_new_threat_signatures(self, other_confidence: float, other_volume: float, round_num: int) -> bool:
        """
        Detect signs of new threat types based on deviation from baseline.
        
        New threats manifest as:
        1. Increased volume of predictions to "other" class (new attack traffic)
        2. Decreased confidence on "other" predictions (model uncertain about new patterns)
           OR high confidence when baseline was zero (new pattern emergence)
        
        Args:
            other_confidence: Current average confidence on "other" class
            other_volume: Current percentage of predictions to "other" class  
            round_num: Current round number
            
        Returns:
            True if new threat signature detected, False otherwise
        """
        if round_num < self.baseline_rounds or self.baseline_other_confidence is None:
            # Still establishing baseline
            return False
        
        # Calculate deviations from baseline
        confidence_drop = self.baseline_other_confidence - other_confidence
        volume_increase = other_volume - self.baseline_other_volume
        
        self.logger.info(f"Round {round_num} 'other' class analysis:")
        self.logger.info(f"  - Baseline 'other' confidence: {self.baseline_other_confidence:.4f}")
        self.logger.info(f"  - Current 'other' confidence: {other_confidence:.4f}")
        self.logger.info(f"  - Confidence drop: {confidence_drop:.4f} (threshold: {self.other_confidence_drop_threshold})")
        self.logger.info(f"  - Baseline 'other' volume: {self.baseline_other_volume:.4f}")
        self.logger.info(f"  - Current 'other' volume: {other_volume:.4f}")
        self.logger.info(f"  - Volume increase: {volume_increase:.4f} (threshold: {self.other_volume_threshold})")
        
        # Anomaly signal: significant increase in "other" volume
        volume_anomaly = volume_increase > self.other_volume_threshold
        
        # Confidence anomaly: either drop from established baseline OR high confidence from zero baseline
        if self.baseline_other_confidence < 0.1:  # Baseline was near-zero (no "other" predictions)
            # Special case: emergence of confident "other" predictions from zero baseline
            confidence_anomaly = other_confidence > 0.5 and volume_anomaly
            if confidence_anomaly:
                self.logger.info(f"  ✓ Detected emergence: baseline near-zero, now confident 'other' predictions")
        else:
            # Normal case: confidence drop from established baseline
            confidence_anomaly = confidence_drop > self.other_confidence_drop_threshold
            if confidence_anomaly:
                self.logger.info(f"  ✓ Detected confidence drop from established baseline")
        
        if volume_anomaly and confidence_anomaly:
            self.logger.warning(f"🚨 NEW THREAT SIGNATURE DETECTED!")
            self.logger.warning(f"  - 'Other' volume increased by {volume_increase:.4f} (baseline: {self.baseline_other_volume:.4f} → current: {other_volume:.4f})")
            if self.baseline_other_confidence < 0.1:
                self.logger.warning(f"  - Confident 'other' predictions emerged (baseline: {self.baseline_other_confidence:.4f} → current: {other_confidence:.4f})")
            else:
                self.logger.warning(f"  - 'Other' confidence dropped by {confidence_drop:.4f} (baseline: {self.baseline_other_confidence:.4f} → current: {other_confidence:.4f})")
            return True
        
        return False
    
    def _log_detection_results(self, metrics: AnomalyMetrics):
        """Log anomaly detection results"""
        
        self.logger.info(f"=== ANOMALY DETECTION ROUND {metrics.round_number} ===")
        self.logger.info(f"Known class confidence: {metrics.known_class_confidence:.4f}")
        self.logger.info(f"Unknown class confidence: {metrics.unknown_class_confidence:.4f}")
        self.logger.info(f"Confidence drop: {metrics.confidence_drop:.4f}")
        self.logger.info(f"Accuracy drop: {metrics.accuracy_drop:.4f}")
        self.logger.info(f"Prediction entropy: {metrics.prediction_entropy:.4f}")
        self.logger.info(f"Anomaly score: {metrics.anomaly_score:.4f}")
        self.logger.info(f"Is anomaly: {metrics.is_anomaly}")
        
        if metrics.is_anomaly:
            self.logger.warning(f"🚨 CONCEPT DRIFT DETECTED in round {metrics.round_number}!")
    
    def get_server_metrics(self, metrics: AnomalyMetrics) -> Dict[str, float]:
        """
        Convert AnomalyMetrics to server-compatible metrics format
        """
        return {
            "unknown_class_confidence": float(metrics.unknown_class_confidence),
            "known_class_confidence": float(metrics.known_class_confidence),
            "anomaly_score": float(metrics.anomaly_score),
            "is_anomaly_detected": bool(metrics.is_anomaly),
            "confidence_drop": float(metrics.confidence_drop),
            "accuracy_drop": float(metrics.accuracy_drop),
            "prediction_entropy": float(metrics.prediction_entropy)
        }
    
    def save_metrics(self, filepath: str):
        """Save metrics history to file"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.metrics_history, f)
    
    def load_metrics(self, filepath: str):
        """Load metrics history from file"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                self.metrics_history = pickle.load(f)


class AdaptiveThresholdDetector(ConceptDriftDetector):
    """
    Enhanced detector that adapts thresholds based on historical performance
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.performance_window = deque(maxlen=5)  # Rolling window of recent performance
        
    def _update_thresholds(self):
        """Dynamically adjust thresholds based on recent performance"""
        if len(self.performance_window) < 3:
            return
            
        recent_scores = [m.anomaly_score for m in self.performance_window]
        mean_score = np.mean(recent_scores)
        std_score = np.std(recent_scores)
        
        # Adjust threshold based on recent variability
        self.anomaly_threshold = mean_score + 2 * std_score
        
        self.logger.info(f"Adapted anomaly threshold to: {self.anomaly_threshold:.4f}")
    
    def detect_anomaly(self, model, test_dataset, server_round: int, all_classes: List[int]) -> AnomalyMetrics:
        """Enhanced detection with adaptive thresholds"""
        
        metrics = super().detect_anomaly(model, test_dataset, server_round, all_classes)
        
        # Update performance window
        self.performance_window.append(metrics)
        
        # Adapt thresholds periodically
        if server_round > self.baseline_rounds and server_round % 3 == 0:
            self._update_thresholds()
        
        return metrics
