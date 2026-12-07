from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

@dataclass
class IntegrationResult:
    event_id: str
    timestamp: str
    edge_results: List[Dict[str, Any]] = field(default_factory=list)
    collaborative_prediction: int = -1
    collaborative_label: str = "ERROR"
    collaborative_score: float = 0.0
    cloud_recorded: bool = False
    agent_status: Dict[str, Any] = field(default_factory=dict)
    drift_status: str = "NOT_CHECKED"
    adaptation_triggered: bool = False
    candidate_created: bool = False
    candidate_validation_status: str = "NOT_APPLICABLE"
    deployment_status: str = "NOT_TRIGGERED"
    rollback_status: str = "NOT_TRIGGERED"
    final_status: str = "SUCCESS"
    errors: List[str] = field(default_factory=list)
