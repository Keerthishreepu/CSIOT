from dataclasses import dataclass
from typing import Optional

@dataclass
class AgentResult:
    agent: str
    prediction: int
    label: str
    score: float
    score_type: str
    status: str
    model_version: str = "1.0"
    uncertainty: Optional[float] = None
    error_message: Optional[str] = None

    def to_dict(self):
        return {
            "agent": self.agent,
            "prediction": self.prediction,
            "label": self.label,
            "score": self.score,
            "score_type": self.score_type,
            "model_version": self.model_version,
            "status": self.status,
            "uncertainty": self.uncertainty,
            "error_message": self.error_message
        }
