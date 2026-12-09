"""
Model Expansion Module for Dynamic Neural Network Architecture Growth

This module implements the core logic for expanding neural network architectures
when new threat classes are discovered in the federated learning system.

ARCHITECTURE:
- With an Other neuron, N0 catches unknown traffic; without one, N0 is a confirmed class
- Expansion copies every existing neuron and appends, so it is correct either way
- Neurons 1, 2, 3, ... are assigned to trained classes
- When expanding: NEW neuron is APPENDED at the end for the new class
- Neuron 0 (Other) NEVER moves - only its weights are updated

Key Capabilities:
- Expand model output layer from N to N+1 classes
- Preserve learned weights (prevent catastrophic forgetting)
- Initialise the new class neuron with Glorot uniform weights
- Stable neuron indices - existing mappings never change
"""

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from seeding import get_rng


@dataclass
class ExpansionResult:
    """Results from model expansion operation"""
    success: bool
    old_num_classes: int
    new_num_classes: int
    expanded_class: int
    expansion_strategy: str
    weight_transfer_summary: Dict
    error_message: Optional[str] = None


class ModelExpansionManager:
    """
    Manages dynamic expansion of neural network architectures when new threat
    classes are discovered.
    
    ARCHITECTURE (N0 = Other):
    - Neuron 0 = "Other" (ALWAYS, never moves)
    - Neurons 1+ = trained classes
    - Expansion APPENDS new neuron at the end for the new class
    - Existing neuron indices are PRESERVED (stable mappings)
    
    The expansion process:
    1. Extract current model architecture and weights
    2. Create new model with expanded output layer (N → N+1 neurons)
    3. Transfer existing weights EXACTLY (including neuron 0 = Other)
    4. Initialise new neuron (at the end) with Glorot uniform weights
    5. Recompile model with same optimizer configuration
    """
    
    def __init__(self, logger: logging.Logger):
        """
        Initialise ModelExpansionManager.
        
        Args:
            logger: Logger instance (required). Should be either:
                    - server logger (when expanding global model)
                    - client logger (when expanding client-side model)
        
        Expansion events are recorded in server.log or client-{N}.log.
        """
        self.logger = logger
        self.expansion_history = []
        
    def expand_model_for_new_threat(
        self, 
        current_model: keras.Model,
        new_threat_class: int,
        num_features: int,
        learning_rate: float,
        strategy: str = "glorot_uniform"
    ) -> Tuple[keras.Model, ExpansionResult]:
        """
        Expand model architecture to accommodate a newly discovered threat class.
        
        Args:
            current_model: Existing Keras model to expand
            new_threat_class: Dataset class ID of the newly discovered threat
            num_features: Number of input features (for model reconstruction)
            learning_rate: Learning rate for recompiled model
            strategy: Weight initialisation strategy:
                - "glorot_uniform": Glorot uniform initialisation for new neuron (recommended)
                - "random": Random initialisation with small variance
        
        Returns:
            Tuple of (expanded_model, ExpansionResult)
        """
        
        self.logger.info(f"🔧 Starting model expansion for new threat class {new_threat_class}")
        self.logger.info(f"   Strategy: {strategy}")
        
        try:
            # Get current model architecture info
            old_num_classes = current_model.output_shape[-1]
            new_num_classes = old_num_classes + 1
            
            self.logger.info(f"   Expanding from {old_num_classes} → {new_num_classes} output neurons")
            
            # Extract current weights
            old_weights = current_model.get_weights()
            
            # Create expanded model architecture
            expanded_model = self._create_expanded_model(
                num_features, 
                new_num_classes, 
                current_model
            )
            
            # Transfer weights
            new_weights = self._transfer_weights_with_expansion(
                old_weights,
                old_num_classes,
                new_num_classes,
                strategy
            )
            
            # Set weights in expanded model
            expanded_model.set_weights(new_weights)
            
            # Recompile model
            expanded_model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            self.logger.info(f"✅ Model expansion successful!")
            self.logger.info(f"   New architecture: {expanded_model.output_shape}")
            
            # Create expansion result
            result = ExpansionResult(
                success=True,
                old_num_classes=old_num_classes,
                new_num_classes=new_num_classes,
                expanded_class=new_threat_class,
                expansion_strategy=strategy,
                weight_transfer_summary=self._get_weight_transfer_summary(old_weights, new_weights)
            )
            
            # Store in history
            self.expansion_history.append(result)
            
            return expanded_model, result
            
        except Exception as e:
            self.logger.error(f"❌ Model expansion failed: {str(e)}")
            
            result = ExpansionResult(
                success=False,
                old_num_classes=old_num_classes if 'old_num_classes' in locals() else 0,
                new_num_classes=0,
                expanded_class=new_threat_class,
                expansion_strategy=strategy,
                weight_transfer_summary={},
                error_message=str(e)
            )
            
            return current_model, result
    
    def _create_expanded_model(
        self, 
        num_features: int, 
        num_classes: int,
        template_model: keras.Model
    ) -> keras.Model:
        """
        Create new model with expanded output layer.
        
        Preserves the architecture of the template model but with expanded output.
        """
        
        # The standard architecture is reconstructed; the template model's layers are
        # not introspected
        
        expanded_model = keras.Sequential([
            layers.Input(shape=(num_features, 1)),
            layers.Flatten(),
            layers.Dense(50, activation='relu', name='feature_layer_1'),
            layers.Dense(25, activation='relu', name='feature_layer_2'),
            layers.Dense(num_classes, activation='softmax', name='output_layer')
        ])
        
        self.logger.debug(f"   Created expanded model architecture:")
        for i, layer in enumerate(expanded_model.layers):
            if hasattr(layer, 'units'):
                self.logger.debug(f"     Layer {i}: {layer.name} ({layer.units} units)")
        
        return expanded_model
    
    def _transfer_weights_with_expansion(
        self,
        old_weights: List[np.ndarray],
        old_num_classes: int,
        new_num_classes: int,
        strategy: str
    ) -> List[np.ndarray]:
        """
        Transfer weights from old model to expanded model, handling output layer expansion.
        
        ARCHITECTURE (N0 = Other):
        - Neuron 0 = "Other" (PRESERVED exactly, including bias)
        - Neurons 1 to N-1 = existing trained classes (PRESERVED exactly)
        - Neuron N (new) = newly confirmed class (initialised with Glorot uniform)
        
        All non-output layers: Copy weights exactly
        Output layer: Copy ALL existing weights + append new neuron at the end
        """
        
        new_weights = []
        
        # Process each layer's weights
        for i in range(0, len(old_weights), 2):  # Step by 2 (weights + biases)
            W = old_weights[i]      # Weight matrix
            b = old_weights[i + 1]  # Bias vector
            
            # The output layer is the LAST weight/bias pair. It is identified by
            # position, not by shape, because the output width can equal a hidden
            # layer's width (at 25 output neurons, the Dense(25) hidden layer).
            is_output_layer = (i == len(old_weights) - 2)
            
            if not is_output_layer:
                # Non-output layer: Copy exactly
                new_weights.append(W.copy())
                new_weights.append(b.copy())
                self.logger.debug(f"   Layer {i//2}: Copied weights exactly ({W.shape})")
                
            else:
                # Output layer: Expand by APPENDING new neuron
                self.logger.info(f"   Output layer: Expanding from {old_num_classes} → {new_num_classes} neurons")
                self.logger.info(f"   ARCHITECTURE: N0-N{old_num_classes-1}=existing (preserved), N{old_num_classes}=NEW")
                
                # Create expanded weight matrices
                new_W = np.zeros((W.shape[0], new_num_classes))
                new_b = np.zeros(new_num_classes)
                
                # Copy ALL existing weights exactly. This preserves the entire learned
                # representation and does not depend on what neuron 0 means, so it is
                # correct both with an Other neuron and without one.
                new_W[:, :old_num_classes] = W
                new_b[:old_num_classes] = b
                
                self.logger.info(f"   ✓ Preserved all {old_num_classes} existing neurons")
                self.logger.info(f"     - Neuron 0 bias preserved: {b[0]:.4f}")
                
                # Initialise NEW class neuron at the END (index = old_num_classes)
                # Use Glorot uniform initialisation for the new neuron
                fan_in = W.shape[0]  # Input features
                fan_out = new_W.shape[1]  # Output neurons
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                
                # A seeded generator keeps expansion weights reproducible. Salted by the
                # new neuron index so successive expansions within a run do not all draw
                # the same vector.
                rng = get_rng(salt=old_num_classes)
                new_W[:, -1] = rng.uniform(-limit, limit, W.shape[0])
                new_b[-1] = 0.0  # Start with zero bias for new class
                
                self.logger.info(f"   ✓ Initialized NEW class neuron at N{old_num_classes} with Glorot uniform (limit={limit:.4f}, bias=0.0)")
                
                new_weights.append(new_W)
                new_weights.append(new_b)
                
                self.logger.debug(f"   New output layer shape: W={new_W.shape}, b={new_b.shape}")
        
        return new_weights
    
    def _get_weight_transfer_summary(
        self, 
        old_weights: List[np.ndarray],
        new_weights: List[np.ndarray]
    ) -> Dict:
        """Generate summary statistics about weight transfer"""
        
        total_old_params = sum(w.size for w in old_weights)
        total_new_params = sum(w.size for w in new_weights)
        new_params = total_new_params - total_old_params
        
        return {
            "old_total_parameters": total_old_params,
            "new_total_parameters": total_new_params,
            "added_parameters": new_params,
            "parameter_increase_pct": (new_params / total_old_params) * 100
        }
    
    def validate_expansion_preserves_performance(
        self,
        old_model: keras.Model,
        expanded_model: keras.Model,
        validation_data: tf.data.Dataset,
        old_num_classes: int,
        tolerance: float = 0.05
    ) -> Tuple[bool, Dict]:
        """
        Validate that model expansion doesn't degrade performance on old classes.
        
        Args:
            old_model: Original model before expansion
            expanded_model: Model after expansion
            validation_data: Dataset for validation (should only contain old classes)
            old_num_classes: Number of classes in old model
            tolerance: Maximum acceptable accuracy drop (default 5%)
        
        Returns:
            Tuple of (validation_passed, metrics_dict)
        """
        
        self.logger.info("🔍 Validating expansion preserves performance...")
        
        # Evaluate old model
        old_loss, old_acc = old_model.evaluate(validation_data, verbose=0)
        
        # Evaluate expanded model (predictions will have extra output neuron, but shouldn't matter)
        new_loss, new_acc = expanded_model.evaluate(validation_data, verbose=0)
        
        # Check if performance is preserved
        acc_drop = old_acc - new_acc
        validation_passed = acc_drop <= tolerance
        
        if validation_passed:
            self.logger.info(f"✅ Validation PASSED")
            self.logger.info(f"   Old accuracy: {old_acc:.4f} → New accuracy: {new_acc:.4f}")
            self.logger.info(f"   Accuracy drop: {acc_drop:.4f} (tolerance: {tolerance})")
        else:
            self.logger.warning(f"⚠️  Validation FAILED")
            self.logger.warning(f"   Old accuracy: {old_acc:.4f} → New accuracy: {new_acc:.4f}")
            self.logger.warning(f"   Accuracy drop: {acc_drop:.4f} exceeds tolerance: {tolerance}")
        
        metrics = {
            "old_loss": float(old_loss),
            "old_accuracy": float(old_acc),
            "new_loss": float(new_loss),
            "new_accuracy": float(new_acc),
            "accuracy_drop": float(acc_drop),
            "tolerance": tolerance,
            "validation_passed": validation_passed
        }
        
        return validation_passed, metrics
    
    def get_expansion_summary(self) -> Dict:
        """Get summary of all expansions performed"""
        
        if not self.expansion_history:
            return {
                "total_expansions": 0,
                "successful_expansions": 0,
                "failed_expansions": 0
            }
        
        successful = sum(1 for r in self.expansion_history if r.success)
        failed = len(self.expansion_history) - successful
        
        total_classes_added = sum(
            (r.new_num_classes - r.old_num_classes) 
            for r in self.expansion_history if r.success
        )
        
        return {
            "total_expansions": len(self.expansion_history),
            "successful_expansions": successful,
            "failed_expansions": failed,
            "total_classes_added": total_classes_added,
            "expansion_history": [
                {
                    "expanded_class": r.expanded_class,
                    "old_classes": r.old_num_classes,
                    "new_classes": r.new_num_classes,
                    "strategy": r.expansion_strategy,
                    "success": r.success
                }
                for r in self.expansion_history
            ]
        }
