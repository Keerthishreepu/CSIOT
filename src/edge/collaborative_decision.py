import yaml
from typing import List, Dict, Any
from src.edge.agent_result import AgentResult

class CollaborativeDecisionEngine:
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.config = self._load_config()
        self.alpha = self.config['collaboration'].get('alpha', 0.6)
        self.beta = self.config['collaboration'].get('beta', 0.9)
        self.agents_config = self.config.get('agents', {})

    def _load_config(self) -> dict:
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to load collaboration config: {e}")

    def evaluate(self, results: List[AgentResult]) -> Dict[str, Any]:
        eligible_agents = []
        metrics = []
        agent_predictions = {}
        
        # Filter successful agents and check beta threshold
        for result in results:
            if result.status == "success":
                agent_name = result.agent
                if agent_name in self.agents_config:
                    metric = self.agents_config[agent_name].get('metric', 0.0)
                    if metric >= self.beta:
                        eligible_agents.append(result)
                        metrics.append(metric)
                    agent_predictions[agent_name] = result.prediction
        
        if not eligible_agents:
            return {
                "final_prediction": -1,
                "final_label": "ERROR",
                "error": "No eligible agents available for collaboration.",
                "status": "failure"
            }
            
        # Calculate weights Wi = Mi / sum(Mj)
        total_metric = sum(metrics)
        weights = {res.agent: (m / total_metric) for res, m in zip(eligible_agents, metrics)}
        
        # Calculate weighted score: Σ(weight_i × prediction_i)
        weighted_score = sum(weights[res.agent] * res.prediction for res in eligible_agents)
        
        # Apply alpha threshold
        final_prediction = 1 if weighted_score >= self.alpha else 0
        final_label = "ATTACK" if final_prediction == 1 else "BENIGN"
        
        return {
            "final_prediction": final_prediction,
            "final_label": final_label,
            "weighted_score": float(weighted_score),
            "threshold": self.alpha,
            "eligible_agents": [res.agent for res in eligible_agents],
            "weights": weights,
            "agent_predictions": agent_predictions,
            "status": "success"
        }
