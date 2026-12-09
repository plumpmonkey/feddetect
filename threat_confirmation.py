"""
Threat Confirmation Workflow Module

Manages the realistic timeline from anomaly detection to threat confirmation
in the federated learning intrusion detection system.

Workflow:
1. Anomaly detected (from ConceptDriftDetector)
2. Start confirmation countdown (configurable delay)
3. Track pending threats
4. Confirm threats after delay period
5. Trigger model expansion

This simulates the real-world process where:
- New threats are detected as anomalies
- Security teams analyse the threat
- After confirmation, systems are updated to specifically recognise the threat
"""

import logging
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class PendingThreat:
    """Represents a threat that has been detected but not yet confirmed"""
    threat_id: str  # Sequential threat identifier (e.g., "threat_1")
    detection_round: int
    confirmation_target_round: int
    status: str = "analyzing"  # analysing, confirmed, rejected
    detection_metrics: Dict = field(default_factory=dict)
    confirmation_timestamp: Optional[datetime] = None
    
    # No dataset_class field: the class is identified post hoc, for evaluation only


@dataclass
class ConfirmationConfig:
    """Configuration for threat confirmation workflow"""
    confirmation_delay_rounds: int = 2  # Rounds between detection and confirmation
    auto_confirm: bool = True  # Automatically confirm after delay (vs manual)
    min_confidence_for_confirmation: float = 0.5  # Minimum confidence to confirm
    max_pending_threats: int = 10  # Maximum threats in pending state


class ThreatConfirmationWorkflow:
    """
    Manages the workflow from anomaly detection to threat confirmation.
    
    This class simulates the realistic process of:
    1. Detecting unusual behaviour (anomaly)
    2. Analysing the threat (confirmation delay)
    3. Confirming specific threat type (trigger model expansion)
    
    Example timeline:
    - Round 3: Class 4 injected, anomaly detected → starts "analysing"
    - Round 4: Threat still analysing (1 round elapsed)
    - Round 5: Threat confirmed (2 rounds elapsed) → trigger model expansion
    """
    
    def __init__(self, config: ConfirmationConfig, logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger('threat_confirmation')
        
        self.pending_threats: Dict[str, PendingThreat] = {}  # threat_id -> PendingThreat
        self.confirmed_threats: Set[str] = set()  # Set of confirmed threat_ids
        self.rejected_threats: Set[str] = set()  # Set of rejected threat_ids
        
        self.confirmation_history = []
        
    def detect_anomaly(
        self, 
        current_round: int,
        threat_id: str,
        detection_metrics: Dict
    ) -> Optional[PendingThreat]:
        """
        Register a newly detected anomaly for confirmation workflow.
        
        Args:
            current_round: Current FL round number
            threat_id: Sequential threat identifier (e.g., "threat_1")
            detection_metrics: Metrics from anomaly detection (confidence, volume, etc.)
        
        Returns:
            PendingThreat if registered successfully, None if already pending/confirmed
        """
        
        # Check if already confirmed
        if threat_id in self.confirmed_threats:
            self.logger.debug(f"Threat {threat_id} already confirmed, skipping")
            return None
        
        # Check if already pending
        if threat_id in self.pending_threats:
            self.logger.debug(f"Threat {threat_id} already pending confirmation")
            return None
        
        # Check pending threats limit
        if len(self.pending_threats) >= self.config.max_pending_threats:
            self.logger.warning(f"⚠️  Maximum pending threats ({self.config.max_pending_threats}) reached")
            return None
        
        # Calculate confirmation target round
        confirmation_target = current_round + self.config.confirmation_delay_rounds
        
        # Create pending threat
        pending_threat = PendingThreat(
            threat_id=threat_id,
            detection_round=current_round,
            confirmation_target_round=confirmation_target,
            status="analyzing",
            detection_metrics=detection_metrics
        )
        
        self.pending_threats[threat_id] = pending_threat
        
        self.logger.info(f"🔍 New threat detected: {threat_id}")
        self.logger.info(f"   Detection round: {current_round}")
        self.logger.info(f"   Confirmation target: Round {confirmation_target} (+{self.config.confirmation_delay_rounds} rounds)")
        self.logger.info(f"   Detection metrics: {detection_metrics}")
        
        return pending_threat
    
    def check_confirmations(self, current_round: int) -> List[str]:
        """
        Check if any pending threats should be confirmed this round.
        
        Args:
            current_round: Current FL round number
        
        Returns:
            List of threat IDs that have been confirmed this round
        """
        
        confirmed_this_round = []
        
        for threat_id, threat in list(self.pending_threats.items()):
            # Check if threat is ready for confirmation
            if (threat.status == "analyzing" and 
                current_round >= threat.confirmation_target_round):
                
                if self.config.auto_confirm:
                    # Automatically confirm threat
                    self._confirm_threat(threat, current_round)
                    confirmed_this_round.append(threat_id)
                else:
                    # Manual confirmation required (would integrate with GUI/API)
                    self.logger.info(f"⏸️  Threat {threat_id} ready for manual confirmation")
        
        return confirmed_this_round
    
    def _confirm_threat(self, threat: PendingThreat, current_round: int):
        """Confirm a pending threat"""
        
        threat.status = "confirmed"
        threat.confirmation_timestamp = datetime.now()
        
        # Move to confirmed set
        self.confirmed_threats.add(threat.threat_id)
        
        # Remove from pending
        if threat.threat_id in self.pending_threats:
            del self.pending_threats[threat.threat_id]
        
        # Record in history
        self.confirmation_history.append({
            "threat_id": threat.threat_id,
            "detection_round": threat.detection_round,
            "confirmation_round": current_round,
            "delay_rounds": current_round - threat.detection_round,
            "detection_metrics": threat.detection_metrics,
            "timestamp": threat.confirmation_timestamp
        })
        
        self.logger.info(f"✅ Threat confirmed: {threat.threat_id}")
        self.logger.info(f"   Detected at round: {threat.detection_round}")
        self.logger.info(f"   Confirmed at round: {current_round}")
        self.logger.info(f"   Analysis duration: {current_round - threat.detection_round} rounds")
    
    def manual_confirm_threat(self, threat_id: str, current_round: int) -> bool:
        """
        Manually confirm a pending threat (for GUI/API integration).
        
        Returns:
            True if confirmation successful, False otherwise
        """
        
        if threat_id not in self.pending_threats:
            self.logger.warning(f"Cannot confirm threat {threat_id}: not in pending threats")
            return False
        
        threat = self.pending_threats[threat_id]
        
        if threat.status != "analyzing":
            self.logger.warning(f"Cannot confirm threat {threat_id}: status is {threat.status}")
            return False
        
        self._confirm_threat(threat, current_round)
        return True
    
    def reject_threat(self, threat_id: str, reason: str = "False positive"):
        """
        Reject a pending threat (determined to be false positive).
        
        Args:
            threat_id: Threat ID to reject
            reason: Reason for rejection
        """
        
        if threat_id not in self.pending_threats:
            self.logger.warning(f"Cannot reject threat {threat_id}: not in pending threats")
            return False
        
        threat = self.pending_threats[threat_id]
        threat.status = "rejected"
        
        # Move to rejected set
        self.rejected_threats.add(threat_id)
        
        # Remove from pending
        del self.pending_threats[threat_id]
        
        self.logger.info(f"❌ Threat rejected: {threat_id}")
        self.logger.info(f"   Reason: {reason}")
        
        return True
    
    def get_pending_threats(self) -> List[PendingThreat]:
        """Get list of all pending threats"""
        return list(self.pending_threats.values())
    
    def get_confirmed_threats(self) -> Set[str]:
        """Get set of all confirmed threat IDs"""
        return self.confirmed_threats.copy()
    
    def is_threat_confirmed(self, threat_id: str) -> bool:
        """Check if a specific threat has been confirmed"""
        return threat_id in self.confirmed_threats
    
    def is_threat_pending(self, threat_id: str) -> bool:
        """Check if a specific threat is pending confirmation"""
        return threat_id in self.pending_threats
    
    def get_workflow_summary(self) -> Dict:
        """Get summary of confirmation workflow status"""
        
        pending_list = [
            {
                "threat_id": t.threat_id,
                "detection_round": t.detection_round,
                "confirmation_target": t.confirmation_target_round,
                "status": t.status
            }
            for t in self.pending_threats.values()
        ]
        
        return {
            "total_confirmed": len(self.confirmed_threats),
            "total_pending": len(self.pending_threats),
            "total_rejected": len(self.rejected_threats),
            "confirmed_threat_ids": sorted(list(self.confirmed_threats)),
            "pending_threats": pending_list,
            "confirmation_history": self.confirmation_history,
            "config": {
                "confirmation_delay_rounds": self.config.confirmation_delay_rounds,
                "auto_confirm": self.config.auto_confirm,
                "max_pending_threats": self.config.max_pending_threats
            }
        }
    
    def reset(self):
        """Reset workflow state (for new simulation)"""
        self.pending_threats.clear()
        self.confirmed_threats.clear()
        self.rejected_threats.clear()
        self.confirmation_history.clear()
        
        self.logger.info("Threat confirmation workflow reset")
