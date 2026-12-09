"""
Knowledge Management System for Realistic Threat Discovery

This module implements the core knowledge separation between CLIENT knowledge
and SERVER evaluation capabilities. It enables realistic concept drift simulation
where new threats are initially unknown and discovered progressively.

Core Components:
- ClientKnowledgeState: Tracks what threats a client has been trained on
- ServerEvaluationState: Tracks which threats have been injected and confirmed
- Class Remapping: Maps dataset classes to current model architecture classes

Separates "injected" (data present) from "known" (model trained) to simulate
threat discovery.
"""

import logging
from typing import List, Dict, Set, Tuple
from includes.colours import Colours
from logs_utils import simple_colored_print, ray_aware_print

logger = logging.getLogger(__name__)


class ClientKnowledgeState:
    """
    Manages what threat classes a client has been trained to recognise.
    
    This class implements the core logic for realistic threat discovery:
    - Clients start knowing only a subset of threats (e.g., just benign traffic)
    - New threats are initially mapped to "other" class
    - Model architecture has N+1 neurons (1 "other" + N known threats)
    - Class mapping dynamically updates as threats are confirmed
    
    ARCHITECTURE (N0 = Other):
    - Neuron 0 is ALWAYS "Other" (catches unknown traffic)
    - Neurons 1, 2, 3, ... are assigned to trained classes in sorted order
    - When a new class is confirmed, it gets the NEXT available neuron index
    - Stable mappings: once a class is assigned to a neuron, it NEVER moves
    
    Example:
        >>> # Start with only benign traffic (class 0)
        >>> state = ClientKnowledgeState([0], dataset_num_classes=8)
        >>> state.model_architecture_classes  # 2 (other + class_0)
        >>> state.get_model_class(0)  # 1 (known, first trained neuron)
        >>> state.get_model_class(4)  # 0 (other)
        >>> 
        >>> # After confirming class 4 as new threat
        >>> state.add_confirmed_threat(4)
        >>> state.model_architecture_classes  # 3 (other + class_0 + class_4)
        >>> state.get_model_class(0)  # 1 (unchanged!)
        >>> state.get_model_class(4)  # 2 (new neuron)
        >>> state.get_model_class(7)  # 0 (still other)
    """
    
    def __init__(self, initial_known_classes: List[int], dataset_num_classes: int, has_other_class: bool = True):
        """
        Initialise client knowledge state.
        
        Args:
            initial_known_classes: List of dataset class indices client knows
                                  (e.g., [0] for benign-only, [0,3,6] for mixed)
            dataset_num_classes: Total number of classes in dataset (2/8/34)
            has_other_class: Whether model has an "other" neuron for unknown threats
                            True for the reserved-output head
                            False for confirmed-class outputs, including adaptive growth
        """
        self.trained_specific_classes = sorted(list(initial_known_classes))
        self.dataset_num_classes = dataset_num_classes
        self.has_other_class = has_other_class
        
        # Model architecture depends on whether the model has an "other" neuron
        if has_other_class:
            # Adaptive mode: N+1 neurons (1 "other" + N known threats)
            self.model_architecture_classes = len(initial_known_classes) + 1
        else:
            # No "other" neuron: exactly N neurons, one per known class
            self.model_architecture_classes = len(initial_known_classes)
        
        # Track if client can detect anomalous traffic
        self.can_detect_other = has_other_class
        
        # Create initial class mapping
        self.class_mapping = self._create_class_mapping()
        
        # Log and print initialisation info
        mode_str = "reserved-output head" if has_other_class else "confirmed-class outputs"
        ray_aware_print(f"{Colours.CYAN.value}ClientKnowledgeState initialized ({mode_str}):{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - Known threats: {self.trained_specific_classes}{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - Model classes: {self.model_architecture_classes}{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - Dataset classes: {self.dataset_num_classes}{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - Class mapping: {self.class_mapping}{Colours.NORMAL.value}", logger)
    
    def _create_class_mapping(self) -> Dict[int, int]:
        """
        Create mapping from dataset classes to model classes.
        
        ARCHITECTURE depends on has_other_class:
        
        has_other_class=True (Adaptive_FedAvg):
        - Neuron 0 is ALWAYS "Other" (catches unknown traffic)
        - Neurons 1, 2, 3, ... are assigned to trained classes
        - Trained classes are assigned neurons in order of discovery/addition
        
        has_other_class=False (confirmed-class head; also plain FedAvg):
        - No "Other" neuron; neuron 0 is an ordinary class output
        - Known classes take neurons 0..N-1 in the order they were learned, exactly as
          the has_other_class=True branch does one neuron higher. Dataset indices equal
          neuron indices only when every class is known from the start and listed in
          ascending order, which is the plain FedAvg case and not the adaptive head's:
          initial classes [0, 1, 7] map to {0:0, 1:1, 7:2}
        - An unconfirmed class has no entry at all, so get_model_class raises for it
        
        Returns:
            Dictionary mapping dataset_class -> model_class
        """
        mapping = {}
        
        if self.has_other_class:
            # Adaptive mode: All unknown classes map to "other" (neuron 0)
            for dataset_class in range(self.dataset_num_classes):
                mapping[dataset_class] = 0  # Default: Other
            
            # Map known classes to model neurons 1, 2, 3, ...
            # Neuron assignment follows the order in trained_specific_classes (stable, not sorted)
            for model_idx, dataset_class in enumerate(self.trained_specific_classes):
                mapping[dataset_class] = model_idx + 1  # +1 because neuron 0 is Other
        else:
            # No "other" neuron: known classes take neurons 0..N-1 in the order they were
            # learned, and an unknown class has no neuron at all: the classifier predicts
            # among confirmed classes only, and unconfirmed examples stay outside fitting.
            # Mapping an unknown class to a neuron would train it as whichever class sits
            # there, which for initial classes [0, 1, 7] is Benign.
            for model_idx, dataset_class in enumerate(self.trained_specific_classes):
                mapping[dataset_class] = model_idx
        
        return mapping
    
    def knows_specific_threat(self, dataset_class: int) -> bool:
        """
        Check if client has been trained on a specific threat class.
        
        Args:
            dataset_class: Dataset class index to check
            
        Returns:
            True if client knows this specific threat, False otherwise
        """
        return dataset_class in self.trained_specific_classes
    
    def get_model_class(self, dataset_class: int) -> int:
        """
        Convert dataset class to current model class.
        
        This is the core remapping function used during training and evaluation.
        
        ARCHITECTURE (N0 = Other):
        - Neuron 0 = Other (returned for unknown classes)
        - Neurons 1+ = Trained classes (in sorted order)
        
        Args:
            dataset_class: Original dataset class (0-33)
            
        Returns:
            Model class index (0 for Other, 1+ for known classes)

        Raises:
            KeyError: without an "other" neuron, when the class is not confirmed. There
                is no neuron that means "unknown", so the caller must exclude the row.
        """
        if self.has_other_class:
            return self.class_mapping.get(dataset_class, 0)  # Default to Other (neuron 0)
        try:
            return self.class_mapping[dataset_class]
        except KeyError:
            raise KeyError(
                f'dataset class {dataset_class} is not confirmed and this architecture has no '
                f'"other" neuron; confirmed classes are {self.trained_specific_classes}') from None
    
    def get_other_class_index(self) -> int:
        """Get model class index for 'other' class. ALWAYS 0 in N0=Other architecture."""
        if not self.has_other_class:
            raise ValueError('this architecture has no "other" neuron; exclude the row instead')
        return 0

    def is_mapped(self, dataset_class: int) -> bool:
        """Whether the class has a neuron. Always true where neuron 0 catches unknowns."""
        return True if self.has_other_class else dataset_class in self.class_mapping
    
    def add_confirmed_threat(self, new_dataset_class: int) -> None:
        """
        Add newly confirmed threat and update model architecture.
        
        ARCHITECTURE (N0 = Other):
        - New class gets assigned to the NEXT available neuron (at the end)
        - Existing class-to-neuron mappings are PRESERVED (stable)
        - Only the new class mapping changes from 0 (Other) to new neuron index
        
        This should be called when:
        1. Anomaly is detected
        2. Threat is analysed and confirmed
        3. Model is ready to expand for specific threat recognition
        
        Args:
            new_dataset_class: Dataset class index of confirmed threat
        """
        if new_dataset_class not in self.trained_specific_classes:
            # Get the neuron index for the new class BEFORE adding
            # It will be the next available neuron (current count + 1)
            new_neuron_idx = len(self.trained_specific_classes) + (1 if self.has_other_class else 0)
            
            # Append WITHOUT sorting to preserve neuron order
            # Sorting would cause existing mappings to change!
            self.trained_specific_classes.append(new_dataset_class)
            # DO NOT SORT - this preserves existing class-to-neuron mappings
            
            self.model_architecture_classes += 1
            
            # Update mapping: only the new class changes, others remain stable
            old_mapping = self.class_mapping.copy()
            # Instead of recreating entire mapping, just update the new class
            self.class_mapping[new_dataset_class] = new_neuron_idx
            
            ray_aware_print(f"{Colours.GREEN.value}🎯 Confirmed new threat: dataset_class {new_dataset_class}{Colours.NORMAL.value}", logger)
            ray_aware_print(f"{Colours.GREEN.value}  - Model expanded from {self.model_architecture_classes - 1} to {self.model_architecture_classes} neurons{Colours.NORMAL.value}", logger)
            ray_aware_print(f"{Colours.GREEN.value}  - New class {new_dataset_class} assigned to Neuron {new_neuron_idx}{Colours.NORMAL.value}", logger)
            ray_aware_print(f"{Colours.CYAN.value}  - Old mapping: {old_mapping}{Colours.NORMAL.value}", logger)
            ray_aware_print(f"{Colours.CYAN.value}  - New mapping: {self.class_mapping}{Colours.NORMAL.value}", logger)
    
    def get_known_classes_list(self) -> List[int]:
        """Get list of all known specific threat classes."""
        return self.trained_specific_classes.copy()
    
    def to_dict(self) -> Dict:
        """
        Serialise state for transmission to clients.
        
        Flower clients are stateless between rounds, so the state is sent in the
        fit_config dictionary.
        
        Returns:
            Dictionary containing all state information
        """
        return {
            'trained_specific_classes': self.trained_specific_classes,
            'dataset_num_classes': self.dataset_num_classes,
            'model_architecture_classes': self.model_architecture_classes,
            'class_mapping': {int(k): int(v) for k, v in self.class_mapping.items()},
            'can_detect_other': self.can_detect_other,
            'has_other_class': self.has_other_class
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ClientKnowledgeState':
        """
        Reconstruct state from dictionary.
        
        Must preserve the exact trained_specific_classes order and
        class_mapping from the server - do NOT re-sort!
        
        Args:
            data: Dictionary from to_dict()
            
        Returns:
            Reconstructed ClientKnowledgeState instance
        """
        # Create a minimal instance, then override its internals
        # __init__ is not used because it sorts the classes
        state = cls.__new__(cls)
        
        # Copy trained_specific_classes WITHOUT sorting (preserve server order)
        state.trained_specific_classes = list(data['trained_specific_classes'])
        state.dataset_num_classes = data['dataset_num_classes']
        state.model_architecture_classes = data['model_architecture_classes']
        state.can_detect_other = data.get('can_detect_other', True)
        state.has_other_class = data.get('has_other_class', True)  # True when the record does not state it
        
        # Use the server's class_mapping directly if provided
        if 'class_mapping' in data:
            state.class_mapping = {int(k): int(v) for k, v in data['class_mapping'].items()}
        else:
            # Fallback for a record without a mapping: recreate it
            state.class_mapping = state._create_class_mapping()
        
        return state


class ServerEvaluationState:
    """
    Manages server's view of the threat landscape.
    
    This class separates:
    - ALL POSSIBLE threats (complete dataset)
    - INJECTED threats (data introduced to system)
    - CONFIRMED threats (system can specifically identify)
    
    Critical distinction for realistic simulation:
    - Injected != Confirmed (time delay for discovery/analysis)
    - Server can evaluate on all data, but client only knows confirmed threats
    
    Example Timeline:
        >>> state = ServerEvaluationState(dataset_num_classes=8, initial_known_classes=[0])
        >>> # Round 1-2: Only benign traffic
        >>> state.confirmed_threats  # [0]
        >>> 
        >>> # Round 3: Inject new attack data
        >>> state.add_injected_class(4)
        >>> state.injected_classes  # [0, 4]
        >>> state.confirmed_threats  # [0] - not confirmed yet!
        >>> 
        >>> # Round 5: After anomaly detection and analysis
        >>> state.confirm_threat_class(4)
        >>> state.confirmed_threats  # [0, 4]
    """
    
    def __init__(self, dataset_num_classes: int, initial_known_classes: List[int]):
        """
        Initialise server evaluation state.
        
        Args:
            dataset_num_classes: Total classes in dataset (2/8/34)
            initial_known_classes: Classes system starts knowing
        """
        self.all_possible_classes = list(range(dataset_num_classes))
        self.injected_classes = sorted(list(initial_known_classes))
        self.confirmed_threats = sorted(list(initial_known_classes))
        
        ray_aware_print(f"{Colours.CYAN.value}ServerEvaluationState initialized:{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - All possible classes: {self.all_possible_classes}{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - Initially injected: {self.injected_classes}{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - Initially confirmed: {self.confirmed_threats}{Colours.NORMAL.value}", logger)
    
    def add_injected_class(self, dataset_class: int) -> None:
        """
        Mark a class as injected (data present in training).
        
        This does NOT mean the system can identify it specifically yet.
        It just means the data has been introduced.
        
        Args:
            dataset_class: Dataset class index being injected
        """
        if dataset_class not in self.injected_classes:
            self.injected_classes.append(dataset_class)
            self.injected_classes.sort()
            ray_aware_print(f"{Colours.MAGENTA.value}💉 Injected new threat data: class {dataset_class}{Colours.NORMAL.value}", logger)
            ray_aware_print(f"{Colours.CYAN.value}  - Injected classes now: {self.injected_classes}{Colours.NORMAL.value}", logger)
    
    def confirm_threat_class(self, dataset_class: int) -> None:
        """
        Confirm that an injected class is now a known specific threat.
        
        This should be called after:
        1. Anomaly detection triggers
        2. Threat analysis completes
        3. Model is ready to train on specific threat
        
        Args:
            dataset_class: Dataset class index being confirmed
        """
        if dataset_class not in self.confirmed_threats:
            self.confirmed_threats.append(dataset_class)
            self.confirmed_threats.sort()
            ray_aware_print(f"{Colours.GREEN.value}✅ Confirmed specific threat: class {dataset_class}{Colours.NORMAL.value}", logger)
            ray_aware_print(f"{Colours.CYAN.value}  - Confirmed threats now: {self.confirmed_threats}{Colours.NORMAL.value}", logger)
    
    def get_injected_but_unconfirmed(self) -> List[int]:
        """
        Get classes that have been injected but not yet confirmed.
        
        These are threats that:
        - Have data in the training set
        - Should be classified as "other"
        - Should trigger anomaly detection
        
        Returns:
            List of dataset class indices
        """
        return [c for c in self.injected_classes if c not in self.confirmed_threats]
    
    def get_not_yet_injected(self) -> List[int]:
        """
        Get classes that haven't been injected yet.
        
        These threats don't exist in the training data yet.
        
        Returns:
            List of dataset class indices
        """
        return [c for c in self.all_possible_classes if c not in self.injected_classes]
    
    def evaluate_threat_detection_capability(self, client_knowledge: ClientKnowledgeState) -> Dict:
        """
        Evaluate system's current threat detection capabilities.
        
        Args:
            client_knowledge: Current client knowledge state
            
        Returns:
            Dictionary with threat categorization
        """
        return {
            'known_specific': client_knowledge.trained_specific_classes,
            'injected_but_unconfirmed': self.get_injected_but_unconfirmed(),
            'not_yet_injected': self.get_not_yet_injected(),
            'confirmed_threats': self.confirmed_threats,
            'injected_classes': self.injected_classes
        }


class ThreatConfirmationWorkflow:
    """
    Manages the workflow from threat detection to confirmation.
    
    Realistic timeline:
    1. Anomaly detected (high "other" volume + low confidence)
    2. Analysis period (N rounds of investigation)
    3. Threat confirmed (ready for specific model training)
    4. Model expansion (add neuron for new threat)
    
    This class tracks pending threat confirmations and manages timing.
    """
    
    def __init__(self, confirmation_delay_rounds: int = 2):
        """
        Initialise threat confirmation workflow.
        
        Args:
            confirmation_delay_rounds: Rounds between detection and confirmation
        """
        self.confirmation_delay = confirmation_delay_rounds
        self.pending_threats = {}  # round_detected -> threat_info
        
        ray_aware_print(f"{Colours.CYAN.value}ThreatConfirmationWorkflow initialized:{Colours.NORMAL.value}", logger)
        ray_aware_print(f"{Colours.CYAN.value}  - Confirmation delay: {confirmation_delay_rounds} rounds{Colours.NORMAL.value}", logger)
    
    def detect_anomaly(self, round_num: int, suspected_class: int = None) -> None:
        """
        Register anomaly detection, start confirmation countdown.
        
        Args:
            round_num: Round when anomaly was detected
            suspected_class: Optional specific class suspected (for tracking)
        """
        if round_num not in self.pending_threats:
            self.pending_threats[round_num] = {
                'detection_round': round_num,
                'confirmation_target': round_num + self.confirmation_delay,
                'suspected_class': suspected_class,
                'status': 'analyzing'
            }
            ray_aware_print(f"{Colours.YELLOW.value}🔍 Anomaly detected at round {round_num}{Colours.NORMAL.value}", logger)
            ray_aware_print(f"{Colours.CYAN.value}  - Confirmation target: round {round_num + self.confirmation_delay}{Colours.NORMAL.value}", logger)
            if suspected_class is not None:
                ray_aware_print(f"{Colours.CYAN.value}  - Suspected class: {suspected_class}{Colours.NORMAL.value}", logger)
    
    def check_threat_confirmations(self, current_round: int) -> List[Dict]:
        """
        Check if any threats should be confirmed this round.
        
        Args:
            current_round: Current federated learning round
            
        Returns:
            List of threat info dictionaries for confirmed threats
        """
        confirmed_threats = []
        
        for detection_round, threat_info in self.pending_threats.items():
            if (current_round >= threat_info['confirmation_target'] and 
                threat_info['status'] == 'analyzing'):
                
                threat_info['status'] = 'confirmed'
                threat_info['confirmation_round'] = current_round
                confirmed_threats.append(threat_info)
                
                ray_aware_print(f"{Colours.GREEN.value}✅ Threat confirmed at round {current_round}{Colours.NORMAL.value}", logger)
                ray_aware_print(f"{Colours.CYAN.value}  - Originally detected at round {detection_round}{Colours.NORMAL.value}", logger)
                ray_aware_print(f"{Colours.CYAN.value}  - Analysis duration: {current_round - detection_round} rounds{Colours.NORMAL.value}", logger)
        
        return confirmed_threats
    
    def get_pending_count(self) -> int:
        """Get number of threats currently under analysis."""
        return sum(1 for t in self.pending_threats.values() if t['status'] == 'analyzing')
    
    def get_confirmed_count(self) -> int:
        """Get number of threats that have been confirmed."""
        return sum(1 for t in self.pending_threats.values() if t['status'] == 'confirmed')


# Helper functions for common operations

def create_initial_knowledge_states(
    initial_known_classes: List[int],
    dataset_num_classes: int,
    has_other_class: bool = True
) -> Tuple[ClientKnowledgeState, ServerEvaluationState]:
    """
    Create initial client and server knowledge states.
    
    Args:
        initial_known_classes: Classes system starts knowing
        dataset_num_classes: Total classes in dataset
        has_other_class: Whether model has "other" neuron (False for FedAvg mode)
        
    Returns:
        Tuple of (client_state, server_state)
    """
    client_state = ClientKnowledgeState(initial_known_classes, dataset_num_classes, has_other_class)
    server_state = ServerEvaluationState(dataset_num_classes, initial_known_classes)
    
    return client_state, server_state


def validate_class_mapping(
    client_state: ClientKnowledgeState,
    test_dataset_classes: List[int]
) -> None:
    """
    Validate that class mapping is working correctly.
    
    Args:
        client_state: Client knowledge state to validate
        test_dataset_classes: List of dataset classes to test
    """
    ray_aware_print(f"{Colours.CYAN.value}Validating class mapping:{Colours.NORMAL.value}", logger)
    
    for dataset_class in test_dataset_classes:
        model_class = client_state.get_model_class(dataset_class)
        is_known = client_state.knows_specific_threat(dataset_class)
        
        status = f"{Colours.GREEN.value}known{Colours.NORMAL.value}" if is_known else f"{Colours.YELLOW.value}other{Colours.NORMAL.value}"
        ray_aware_print(f"{Colours.CYAN.value}  - Dataset class {dataset_class} -> Model class {model_class} ({status}){Colours.NORMAL.value}", logger)
    
    other_idx = client_state.get_other_class_index()
    ray_aware_print(f"{Colours.CYAN.value}  - 'Other' class index: {other_idx}{Colours.NORMAL.value}", logger)
