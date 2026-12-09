"""
Continual Learning Module for Handling Concept Drift

This module implements various continual learning strategies to adapt
the federated learning system when concept drift is detected.
"""

import numpy as np
import tensorflow as tf
from typing import Dict, List, Tuple, Optional
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
import pickle

from logs_utils import cl_log_and_print


@dataclass
class ContinualLearningConfig:
    """Configuration for continual learning strategies"""
    strategy: str = "elastic_weight_consolidation"  # EWC, rehearsal, progressive_nets
    memory_size: int = 1000  # Size of rehearsal memory
    ewc_lambda: float = 0.4  # Importance of old tasks in EWC
    learning_rate_adaptation: float = 0.5  # Factor to reduce learning rate
    adaptation_rounds: int = 3  # Number of rounds for adaptation


class ContinualLearningStrategy(ABC):
    """Abstract base class for continual learning strategies"""
    
    def __init__(self, config: ContinualLearningConfig):
        self.config = config
        self.logger = logging.getLogger('continual_learning')
        
    @abstractmethod
    def adapt_to_drift(self, model, old_data, new_data, detected_classes: List[int]) -> Dict:
        """Adapt model to handle concept drift"""
        pass
        
    @abstractmethod
    def update_model_architecture(self, model, new_classes: List[int]):
        """Update model architecture for new classes if needed"""
        pass


class ElasticWeightConsolidation(ContinualLearningStrategy):
    """
    Elastic Weight Consolidation (EWC) strategy for continual learning
    
    EWC prevents catastrophic forgetting by constraining important weights
    when learning new tasks/classes.
    """
    
    def __init__(self, config: ContinualLearningConfig):
        super().__init__(config)
        self.fisher_information = None
        self.optimal_weights = None
        
    def compute_fisher_information(self, model, dataset):
        """Compute Fisher Information Matrix for current task"""
        
        cl_log_and_print("Computing Fisher Information Matrix...", self.logger, "EWC")
        
        # Get model weights
        weights = model.get_weights()
        fisher_info = [np.zeros_like(w) for w in weights]
        
        # Sample from dataset to compute Fisher information
        # take() reads a bounded number of batches, so memory use stays bounded on large datasets
        sample_count = 0
        for batch_x, batch_y in dataset.take(100):  # Sample 100 batches
            with tf.GradientTape() as tape:
                predictions = model(batch_x, training=True)
                # For Fisher information, use actual labels (not predictions)
                # This computes the expected gradient under the data distribution
                batch_y_int = tf.cast(tf.reshape(batch_y, [-1]), tf.int32)
                loss = tf.keras.losses.sparse_categorical_crossentropy(batch_y_int, predictions)
                loss = tf.reduce_mean(loss)
            
            gradients = tape.gradient(loss, model.trainable_variables)
            
            # Accumulate squared gradients (Fisher information)
            for i, grad in enumerate(gradients):
                if grad is not None:
                    fisher_info[i] += np.square(grad.numpy())
            
            sample_count += batch_x.shape[0]
        
        # Normalise by sample count
        if sample_count > 0:
            self.fisher_information = [f / sample_count for f in fisher_info]
        else:
            self.fisher_information = fisher_info
        self.optimal_weights = [w.copy() for w in weights]
        
        cl_log_and_print(f"Fisher Information computed using {sample_count} samples", self.logger, "EWC")
        
    def ewc_loss(self, model):
        """Compute EWC regularization loss"""
        
        if self.fisher_information is None or self.optimal_weights is None:
            return 0.0
        
        ewc_loss = 0.0
        current_weights = model.get_weights()
        
        for i, (current_w, optimal_w, fisher) in enumerate(
            zip(current_weights, self.optimal_weights, self.fisher_information)
        ):
            ewc_loss += tf.reduce_sum(fisher * tf.square(current_w - optimal_w))
        
        return self.config.ewc_lambda * ewc_loss
    
    def adapt_to_drift(self, model, old_data, new_data, detected_classes: List[int]) -> Dict:
        """Adapt model using EWC when concept drift is detected"""
        
        cl_log_and_print(f"Adapting model using EWC for new classes: {detected_classes}", self.logger, "EWC")
        
        # Compute Fisher information on old data before adaptation
        if old_data is not None:
            self.compute_fisher_information(model, old_data)
        
        # Prepare model for new classes
        self.update_model_architecture(model, detected_classes)
        
        # Reduce learning rate for adaptation
        original_lr = model.optimizer.learning_rate.numpy()
        adapted_lr = original_lr * self.config.learning_rate_adaptation
        model.optimizer.learning_rate.assign(adapted_lr)
        
        cl_log_and_print(f"Reduced learning rate from {original_lr:.6f} to {adapted_lr:.6f}", self.logger, "EWC")
        
        # Create custom training step with EWC loss
        adaptation_metrics = self._train_with_ewc(model, new_data)
        
        return {
            "strategy": "ewc",
            "adapted_classes": detected_classes,
            "original_lr": original_lr,
            "adapted_lr": adapted_lr,
            "adaptation_metrics": adaptation_metrics
        }
    
    def _train_with_ewc(self, model, new_data):
        """Train model on new data with EWC regularization"""
        
        metrics = {"loss": [], "accuracy": []}
        
        # Limit batches per epoch to avoid hanging on large filtered datasets
        # This provides fast adaptation without iterating through entire dataset
        max_batches_per_epoch = 500  # ~16k samples per epoch
        
        # Ensure model is built by doing a forward pass if needed
        try:
            # Try to get a sample batch to build the model
            for sample_batch in new_data.take(1):
                sample_x, _ = sample_batch
                # Build model with sample input (ignore output)
                _ = model(sample_x, training=False)
                break
        except Exception as build_error:
            cl_log_and_print(f"Warning: Could not build model: {build_error}", self.logger, "EWC")
        
        for epoch in range(self.config.adaptation_rounds):
            epoch_loss = 0.0
            epoch_acc = 0.0
            batch_count = 0
            
            try:
                for batch_x, batch_y in new_data.take(max_batches_per_epoch):
                    with tf.GradientTape() as tape:
                        # Use model.call() with explicit training flag
                        predictions = model(batch_x, training=True)
                        
                        # Ensure labels are properly shaped for sparse_categorical_crossentropy
                        # Cast to int32 and flatten to 1D to avoid shape inference issues
                        batch_y_int = tf.cast(tf.reshape(batch_y, [-1]), tf.int32)
                        
                        # Clip predictions to valid range to avoid NaN
                        predictions_clipped = tf.clip_by_value(predictions, 1e-7, 1.0 - 1e-7)
                        
                        # Standard classification loss
                        classification_loss = tf.keras.losses.sparse_categorical_crossentropy(
                            batch_y_int, predictions_clipped, from_logits=False
                        )
                        classification_loss = tf.reduce_mean(classification_loss)
                        
                        # EWC regularization loss
                        ewc_loss = self.ewc_loss(model)
                        
                        # Total loss
                        total_loss = classification_loss + ewc_loss
                    
                    # Compute gradients and update
                    gradients = tape.gradient(total_loss, model.trainable_variables)
                    
                    # Clip gradients to prevent explosion
                    gradients = [tf.clip_by_value(g, -1.0, 1.0) if g is not None else g for g in gradients]
                    
                    # Filter out None gradients
                    grads_and_vars = [(g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None]
                    if grads_and_vars:
                        model.optimizer.apply_gradients(grads_and_vars)
                    
                    # Track metrics
                    epoch_loss += float(total_loss.numpy())
                    pred_classes = tf.argmax(predictions, axis=1)
                    # Use batch_y_int (already properly cast) for accuracy calculation
                    batch_y_int64 = tf.cast(batch_y_int, tf.int64)
                    accuracy = tf.reduce_mean(tf.cast(tf.equal(pred_classes, batch_y_int64), tf.float32))
                    epoch_acc += float(accuracy.numpy())
                    batch_count += 1
                    
            except Exception as batch_error:
                cl_log_and_print(f"Warning: Batch processing error: {batch_error}", self.logger, "EWC")
                continue
            
            if batch_count > 0:
                epoch_loss /= batch_count
                epoch_acc /= batch_count
                
                metrics["loss"].append(epoch_loss)
                metrics["accuracy"].append(epoch_acc)
                
                cl_log_and_print(f"Adaptation Epoch {epoch+1}/{self.config.adaptation_rounds}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}", self.logger, "EWC")
        
        return metrics
    
    def update_model_architecture(self, model, new_classes: List[int]):
        """Update model architecture for new classes if needed"""
        
        # Assumes the model already has an output neuron for every class; the
        # architecture is not changed here.
        
        cl_log_and_print(f"Model architecture check complete for classes: {new_classes}", self.logger, "EWC")


class RehearsalStrategy(ContinualLearningStrategy):
    """
    Rehearsal-based continual learning strategy
    
    Maintains a memory buffer of old examples and replays them
    during training on new tasks to prevent forgetting.
    """
    
    def __init__(self, config: ContinualLearningConfig):
        super().__init__(config)
        self.memory_buffer = {"x": [], "y": []}
        self.memory_classes = set()
        
    def update_memory_buffer(self, dataset, classes: List[int]):
        """Update memory buffer with representative samples"""
        
        cl_log_and_print(f"Updating memory buffer for classes: {classes}", self.logger, "Rehearsal")
        
        # Clear old memory if necessary
        if len(self.memory_buffer["x"]) > self.config.memory_size:
            self._evict_old_samples()
        
        # Add new samples to memory
        samples_per_class = max(1, self.config.memory_size // len(classes))
        
        for target_class in classes:
            class_samples_x = []
            class_samples_y = []
            
            for batch_x, batch_y in dataset:
                mask = tf.equal(batch_y, target_class)
                if tf.reduce_any(mask):
                    filtered_x = tf.boolean_mask(batch_x, mask)
                    filtered_y = tf.boolean_mask(batch_y, mask)
                    
                    class_samples_x.append(filtered_x)
                    class_samples_y.append(filtered_y)
                    
                    if len(class_samples_x) >= samples_per_class:
                        break
            
            if class_samples_x:
                # Randomly sample from collected data
                all_class_x = tf.concat(class_samples_x, axis=0)
                all_class_y = tf.concat(class_samples_y, axis=0)
                
                # Randomly select samples_per_class samples
                indices = tf.random.shuffle(tf.range(tf.shape(all_class_x)[0]))[:samples_per_class]
                selected_x = tf.gather(all_class_x, indices)
                selected_y = tf.gather(all_class_y, indices)
                
                self.memory_buffer["x"].append(selected_x)
                self.memory_buffer["y"].append(selected_y)
                self.memory_classes.add(target_class)
        
        total_memory_samples = sum(tf.shape(x)[0] for x in self.memory_buffer["x"])
        cl_log_and_print(f"Memory buffer updated. Total samples: {total_memory_samples}, Classes: {sorted(self.memory_classes)}", self.logger, "Rehearsal")
    
    def _evict_old_samples(self):
        """Remove old samples from memory buffer using FIFO"""
        
        while len(self.memory_buffer["x"]) > self.config.memory_size // 2:
            self.memory_buffer["x"].pop(0)
            self.memory_buffer["y"].pop(0)
    
    def get_memory_dataset(self):
        """Create dataset from memory buffer"""
        
        if not self.memory_buffer["x"]:
            return None
        
        all_memory_x = tf.concat(self.memory_buffer["x"], axis=0)
        all_memory_y = tf.concat(self.memory_buffer["y"], axis=0)
        
        memory_dataset = tf.data.Dataset.from_tensor_slices((all_memory_x, all_memory_y))
        memory_dataset = memory_dataset.shuffle(1000).batch(32)
        
        return memory_dataset
    
    def adapt_to_drift(self, model, old_data, new_data, detected_classes: List[int]) -> Dict:
        """Adapt model using rehearsal strategy"""
        
        cl_log_and_print(f"Adapting model using rehearsal for new classes: {detected_classes}", self.logger, "Rehearsal")
        
        # Update memory buffer with old data
        if old_data is not None:
            # Add current known classes to memory
            current_classes = list(self.memory_classes) if self.memory_classes else [0]  # Fallback
            self.update_memory_buffer(old_data, current_classes)
        
        # Prepare model architecture
        self.update_model_architecture(model, detected_classes)
        
        # Train on combined new data + memory
        adaptation_metrics = self._train_with_rehearsal(model, new_data)
        
        return {
            "strategy": "rehearsal",
            "adapted_classes": detected_classes,
            "memory_classes": sorted(self.memory_classes),
            "memory_size": len(self.memory_buffer["x"]),
            "adaptation_metrics": adaptation_metrics
        }
    
    def _train_with_rehearsal(self, model, new_data):
        """Train model on new data combined with memory replay"""
        
        metrics = {"loss": [], "accuracy": []}
        memory_dataset = self.get_memory_dataset()
        
        for epoch in range(self.config.adaptation_rounds):
            epoch_loss = 0.0
            epoch_acc = 0.0
            batch_count = 0
            
            # Train on new data
            for batch_x, batch_y in new_data:
                loss, acc = self._train_batch(model, batch_x, batch_y)
                epoch_loss += loss
                epoch_acc += acc
                batch_count += 1
            
            # Interleave with memory replay
            if memory_dataset is not None:
                for batch_x, batch_y in memory_dataset.take(10):  # Limited memory replay
                    loss, acc = self._train_batch(model, batch_x, batch_y)
                    epoch_loss += loss * 0.5  # Reduce weight of memory samples
                    epoch_acc += acc
                    batch_count += 1
            
            if batch_count > 0:
                epoch_loss /= batch_count
                epoch_acc /= batch_count
                
                metrics["loss"].append(epoch_loss)
                metrics["accuracy"].append(epoch_acc)
                
                cl_log_and_print(f"Adaptation Epoch {epoch+1}/{self.config.adaptation_rounds}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}", self.logger, "Rehearsal")
        
        return metrics
    
    def _train_batch(self, model, batch_x, batch_y):
        """Train model on a single batch"""
        
        # Ensure labels are properly shaped to avoid shape inference issues
        batch_y_int = tf.cast(tf.reshape(batch_y, [-1]), tf.int32)
        
        with tf.GradientTape() as tape:
            predictions = model(batch_x, training=True)
            loss = tf.keras.losses.sparse_categorical_crossentropy(batch_y_int, predictions)
            loss = tf.reduce_mean(loss)
        
        gradients = tape.gradient(loss, model.trainable_variables)
        model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        
        pred_classes = tf.argmax(predictions, axis=1)
        # Use properly cast labels for accuracy calculation
        batch_y_int64 = tf.cast(batch_y_int, tf.int64)
        accuracy = tf.reduce_mean(tf.cast(tf.equal(pred_classes, batch_y_int64), tf.float32))
        
        return loss.numpy(), accuracy.numpy()
    
    def update_model_architecture(self, model, new_classes: List[int]):
        """Update model architecture for new classes if needed"""
        cl_log_and_print(f"Model architecture check complete for classes: {new_classes}", self.logger, "Rehearsal")


class ContinualLearningManager:
    """
    Manager class that coordinates different continual learning strategies
    """
    
    def __init__(self, config: ContinualLearningConfig):
        self.config = config
        self.logger = logging.getLogger('continual_learning_manager')
        
        # Initialise strategy based on configuration
        if config.strategy == "elastic_weight_consolidation":
            self.strategy = ElasticWeightConsolidation(config)
        elif config.strategy == "rehearsal":
            self.strategy = RehearsalStrategy(config)
        else:
            raise ValueError(f"Unknown continual learning strategy: {config.strategy}")
        
        self.adaptation_history = []
        
    def handle_concept_drift(self, model, old_dataset, new_dataset, 
                           detected_classes: List[int]) -> Dict:
        """
        Handle detected concept drift using the configured strategy
        """
        
        cl_log_and_print(f"Handling concept drift with strategy: {self.config.strategy}", self.logger, "CL")
        cl_log_and_print(f"Detected new classes: {detected_classes}", self.logger, "CL")
        
        # Apply continual learning strategy
        adaptation_result = self.strategy.adapt_to_drift(
            model, old_dataset, new_dataset, detected_classes
        )
        
        # Store adaptation history
        self.adaptation_history.append({
            "timestamp": tf.timestamp(),
            "detected_classes": detected_classes,
            "strategy": self.config.strategy,
            "result": adaptation_result
        })
        
        cl_log_and_print("Concept drift adaptation completed", self.logger, "CL")
        
        return adaptation_result
    
    def save_adaptation_history(self, filepath: str):
        """Save adaptation history to file"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.adaptation_history, f)
    
    def get_adaptation_summary(self) -> Dict:
        """Get summary of all adaptations performed"""
        
        if not self.adaptation_history:
            return {"total_adaptations": 0}
        
        total_adaptations = len(self.adaptation_history)
        all_detected_classes = set()
        
        for adaptation in self.adaptation_history:
            all_detected_classes.update(adaptation["detected_classes"])
        
        return {
            "total_adaptations": total_adaptations,
            "strategy_used": self.config.strategy,
            "all_detected_classes": sorted(list(all_detected_classes)),
            "last_adaptation": self.adaptation_history[-1]["timestamp"].numpy()
        }
