"""
Threat Discovery Mapper Module

Maps discovered threats (identified through anomaly detection) to dataset classes
for evaluation purposes only. Learning and evaluation are kept apart:

1. LEARNING: System expands based on "unknown threat N" without knowing dataset labels
2. EVALUATION: Post-hoc analysis maps threats to dataset classes for validation metrics

This simulates realistic threat discovery where:
- Anomalies are detected without knowing specific attack types
- Model expands to accommodate new patterns
- Later analysis (or human labelling) determines what the threats actually are

The mapping half of this module is not called by the simulation. Only
register_new_threat and confirm_threat are called, both from improved_server.py. The
class a new neuron is named after comes from the injection schedule there,
sorted(unknown_injected)[0], and never from any analysis in this file. The two
discover_mapping_* methods and the lookups that read their results are unused; the
per-method notes below say which of the two can support attribution from evidence.
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import Counter


@dataclass
class DiscoveredThreat:
    """Represents a threat discovered through anomaly detection"""
    threat_id: str  # e.g., "threat_1", "threat_2"
    threat_index: int  # Sequential index: 1, 2, 3...
    discovered_round: int
    confirmed_round: Optional[int] = None
    neuron_index: Optional[int] = None  # Which output neuron was assigned
    
    # Post-hoc mapping (discovered through analysis, NOT used for learning)
    dominant_dataset_class: Optional[int] = None
    dataset_class_distribution: Dict[int, float] = field(default_factory=dict)
    
    # How the mapping was discovered
    mapping_method: Optional[str] = None  # "confusion_matrix", "other_analysis", "manual"
    mapping_confidence: float = 0.0  # 0.0 to 1.0


class ThreatDiscoveryMapper:
    """
    Manages the mapping between discovered threats and dataset classes.
    
    Key Principle: The learning process uses threat IDs (threat_1, threat_2, etc.)
    without knowledge of dataset classes. Mapping to dataset classes happens
    post-hoc for evaluation purposes only.
    
    Workflow:
    1. Anomaly detected → Assign sequential threat ID ("threat_1")
    2. Confirm threat → Trigger model expansion for "threat_1"
    3. Discover mapping → Analyse what dataset classes the new neuron detects
    4. Evaluate → Use mapping to compute per-class metrics
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger('threat_discovery')
        
        # Sequential threat tracking (order of discovery)
        self.discovered_threats: Dict[str, DiscoveredThreat] = {}  # threat_id -> DiscoveredThreat
        self.threat_counter: int = 0  # For generating sequential IDs
        
        # Mappings for evaluation
        self.threat_to_dataset_class: Dict[str, int] = {}  # threat_id -> dominant dataset class
        self.dataset_class_to_threat: Dict[int, str] = {}  # dataset class -> threat_id
        
        # Neuron assignment tracking
        self.neuron_to_threat: Dict[int, str] = {}  # neuron_index -> threat_id
        self.threat_to_neuron: Dict[str, int] = {}  # threat_id -> neuron_index
        
    def register_new_threat(self, discovered_round: int) -> str:
        """
        Register a newly detected threat (anomaly confirmed).
        
        This happens when anomaly detection identifies unknown patterns.
        No dataset class knowledge is used here - purely sequential assignment.
        
        Args:
            discovered_round: FL round when threat was first detected
        
        Returns:
            threat_id: Sequential threat identifier (e.g., "threat_1")
        """
        self.threat_counter += 1
        threat_id = f"threat_{self.threat_counter}"
        
        threat = DiscoveredThreat(
            threat_id=threat_id,
            threat_index=self.threat_counter,
            discovered_round=discovered_round
        )
        
        self.discovered_threats[threat_id] = threat
        
        self.logger.info(f"🆕 Registered new threat: {threat_id}")
        self.logger.info(f"   Discovery round: {discovered_round}")
        self.logger.info(f"   Total discovered threats: {self.threat_counter}")
        
        return threat_id
    
    def confirm_threat(self, threat_id: str, confirmed_round: int, neuron_index: int):
        """
        Confirm a threat and assign it to a model neuron.
        
        This happens after confirmation delay when model expansion occurs.
        
        Args:
            threat_id: The threat being confirmed
            confirmed_round: FL round when threat was confirmed
            neuron_index: Which output neuron was assigned to this threat
        """
        if threat_id not in self.discovered_threats:
            self.logger.error(f"Cannot confirm unknown threat: {threat_id}")
            return
        
        threat = self.discovered_threats[threat_id]
        threat.confirmed_round = confirmed_round
        threat.neuron_index = neuron_index
        
        # Track neuron assignment
        self.neuron_to_threat[neuron_index] = threat_id
        self.threat_to_neuron[threat_id] = neuron_index
        
        self.logger.info(f"✅ Confirmed threat: {threat_id}")
        self.logger.info(f"   Confirmation round: {confirmed_round}")
        self.logger.info(f"   Assigned neuron: {neuron_index}")
    
    def discover_mapping_from_confusion_matrix(
        self, 
        threat_id: str,
        confusion_matrix: np.ndarray,
        dataset_classes: List[int],
        other_class_index: int
    ) -> Optional[int]:
        """
        Discover which dataset class a threat represents by analysing the confusion matrix.
        
        This is POST-HOC analysis - happens AFTER model expansion for evaluation.
        Identifies which dataset class most frequently maps to the threat's neuron.
        
        Not called by the simulation, and not usable for attribution at expansion time. It reads
        the new neuron's column, but a freshly expanded neuron attracts a class's
        traffic only once clients have trained on that class, which requires the
        attribution to have been made already. It can corroborate a mapping some
        rounds after expansion; it cannot produce one at the round the attribution is
        needed. discover_mapping_from_other_samples below reads the signal that is
        available then.
        
        Args:
            threat_id: The threat to map
            confusion_matrix: Confusion matrix (rows=true, cols=predicted)
            dataset_classes: List of dataset class IDs (in matrix row order)
            other_class_index: Index of "other" class in predictions
        
        Returns:
            Dominant dataset class ID, or None if mapping unclear
        """
        if threat_id not in self.discovered_threats:
            self.logger.error(f"Cannot map unknown threat: {threat_id}")
            return None
        
        threat = self.discovered_threats[threat_id]
        
        if threat.neuron_index is None:
            self.logger.warning(f"Cannot map threat {threat_id}: no neuron assigned yet")
            return None
        
        neuron_idx = threat.neuron_index
        
        # Analyse which dataset classes predict to this neuron
        # confusion_matrix shape: (num_dataset_classes, num_model_neurons)
        predictions_to_neuron = confusion_matrix[:, neuron_idx]
        
        # Calculate distribution
        total_predictions = predictions_to_neuron.sum()
        if total_predictions == 0:
            self.logger.warning(f"No predictions to neuron {neuron_idx} for {threat_id}")
            return None
        
        distribution = {}
        for i, count in enumerate(predictions_to_neuron):
            if count > 0:
                dataset_class = dataset_classes[i]
                proportion = count / total_predictions
                distribution[dataset_class] = proportion
        
        if not distribution:
            return None
        
        # Find dominant class
        dominant_class = max(distribution.items(), key=lambda x: x[1])
        dominant_class_id = dominant_class[0]
        dominant_proportion = dominant_class[1]
        
        # Update threat mapping
        threat.dominant_dataset_class = dominant_class_id
        threat.dataset_class_distribution = distribution
        threat.mapping_method = "confusion_matrix"
        threat.mapping_confidence = dominant_proportion
        
        # Update lookup tables
        self.threat_to_dataset_class[threat_id] = dominant_class_id
        self.dataset_class_to_threat[dominant_class_id] = threat_id
        
        self.logger.info(f"🔍 Discovered mapping for {threat_id}:")
        self.logger.info(f"   Dominant dataset class: {dominant_class_id} ({dominant_proportion:.1%})")
        self.logger.info(f"   Distribution: {distribution}")
        self.logger.info(f"   Method: confusion_matrix")
        
        return dominant_class_id
    
    def discover_mapping_from_other_samples(
        self,
        threat_id: str,
        true_labels: np.ndarray,
        predicted_classes: np.ndarray,
        other_class_index: int
    ) -> Optional[int]:
        """
        Discover mapping by analysing which dataset classes are predicted as "other".
        
        This analyses the samples that triggered the anomaly detection.
        
        Not called by the simulation. It can support attribution from evidence: it
        reads traffic routed to c_other, which is available at the round a threat
        registers and does not depend on the new neuron existing.
        
        Args:
            threat_id: The threat to map
            true_labels: True dataset class labels
            predicted_classes: Model predictions
            other_class_index: Index of "other" class
        
        Returns:
            Dominant dataset class in "other" predictions
        """
        if threat_id not in self.discovered_threats:
            self.logger.error(f"Cannot map unknown threat: {threat_id}")
            return None
        
        threat = self.discovered_threats[threat_id]
        
        # Find samples predicted as "other"
        other_mask = (predicted_classes == other_class_index)
        other_true_labels = true_labels[other_mask]
        
        if len(other_true_labels) == 0:
            self.logger.warning(f"No 'other' predictions found for {threat_id}")
            return None
        
        # Count dataset class distribution in "other"
        class_counts = Counter(other_true_labels)
        total = len(other_true_labels)
        
        distribution = {int(cls): count / total for cls, count in class_counts.items()}
        
        # Find dominant class
        dominant_class_id = int(class_counts.most_common(1)[0][0])
        dominant_proportion = distribution[dominant_class_id]
        
        # Update threat mapping
        threat.dominant_dataset_class = dominant_class_id
        threat.dataset_class_distribution = distribution
        threat.mapping_method = "other_analysis"
        threat.mapping_confidence = dominant_proportion
        
        # Update lookup tables
        self.threat_to_dataset_class[threat_id] = dominant_class_id
        self.dataset_class_to_threat[dominant_class_id] = threat_id
        
        self.logger.info(f"🔍 Discovered mapping for {threat_id}:")
        self.logger.info(f"   Dominant dataset class: {dominant_class_id} ({dominant_proportion:.1%})")
        self.logger.info(f"   Distribution in 'other': {distribution}")
        self.logger.info(f"   Method: other_analysis")
        
        return dominant_class_id
    
    def get_threat_for_dataset_class(self, dataset_class: int) -> Optional[str]:
        """Get threat ID for a dataset class (if mapping exists)"""
        return self.dataset_class_to_threat.get(dataset_class)
    
    def get_dataset_class_for_threat(self, threat_id: str) -> Optional[int]:
        """Get dataset class for a threat ID (if mapping discovered)"""
        return self.threat_to_dataset_class.get(threat_id)
    
    def get_neuron_for_threat(self, threat_id: str) -> Optional[int]:
        """Get neuron index for a threat"""
        return self.threat_to_neuron.get(threat_id)
    
    def get_threat_for_neuron(self, neuron_index: int) -> Optional[str]:
        """Get threat ID for a neuron"""
        return self.neuron_to_threat.get(neuron_index)
    
    def get_all_discovered_threats(self) -> List[DiscoveredThreat]:
        """Get list of all discovered threats"""
        return sorted(
            self.discovered_threats.values(),
            key=lambda t: t.threat_index
        )
    
    def get_mapped_threats(self) -> List[DiscoveredThreat]:
        """Get threats that have been mapped to dataset classes"""
        return [
            t for t in self.discovered_threats.values()
            if t.dominant_dataset_class is not None
        ]
    
    def get_unmapped_threats(self) -> List[DiscoveredThreat]:
        """Get threats that haven't been mapped yet"""
        return [
            t for t in self.discovered_threats.values()
            if t.dominant_dataset_class is None
        ]
    
    def get_discovery_summary(self) -> Dict:
        """Get summary of threat discovery status"""
        return {
            "total_discovered": self.threat_counter,
            "total_mapped": len(self.threat_to_dataset_class),
            "total_unmapped": self.threat_counter - len(self.threat_to_dataset_class),
            "threats": [
                {
                    "threat_id": t.threat_id,
                    "threat_index": t.threat_index,
                    "discovered_round": t.discovered_round,
                    "confirmed_round": t.confirmed_round,
                    "neuron_index": t.neuron_index,
                    "dominant_dataset_class": t.dominant_dataset_class,
                    "mapping_method": t.mapping_method,
                    "mapping_confidence": t.mapping_confidence,
                    "distribution": t.dataset_class_distribution
                }
                for t in self.get_all_discovered_threats()
            ]
        }
    
    def reset(self):
        """Reset all mappings (for new simulation)"""
        self.discovered_threats.clear()
        self.threat_to_dataset_class.clear()
        self.dataset_class_to_threat.clear()
        self.neuron_to_threat.clear()
        self.threat_to_neuron.clear()
        self.threat_counter = 0
        
        self.logger.info("Threat discovery mapper reset")
