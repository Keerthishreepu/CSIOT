import logging
from typing import List, Dict, Any, Optional
import pandas as pd
from datetime import datetime

from src.edge.rf_agent import RandomForestAgent
from src.edge.lr_agent import LogisticRegressionAgent
from src.edge.svm_agent import LinearSVMAgent
from src.edge.collaborative_decision import CollaborativeDecisionEngine

logger = logging.getLogger(__name__)

class EdgeIDS:
    def __init__(self, 
                 rf_model_path: str,
                 lr_model_path: str,
                 svm_model_path: str,
                 imputer_path: str,
                 collab_config_path: str,
                 mode: str = "collaborative",
                 single_agent_name: str = "rf",
                 cloud_client=None):
                 
        self.mode = mode
        self.single_agent_name = single_agent_name
        self.cloud_client = cloud_client
        
        self.agents = {
            "rf": RandomForestAgent(rf_model_path, imputer_path),
            "lr": LogisticRegressionAgent(lr_model_path, imputer_path),
            "svm": LinearSVMAgent(svm_model_path, imputer_path)
        }
        
        for name, agent in self.agents.items():
            try:
                agent.load()
            except Exception as e:
                logger.error(f"Failed to load agent {name}: {e}")
                
        self.collaborative_engine = CollaborativeDecisionEngine(collab_config_path)

    def _send_telemetry(self, result: Dict[str, Any]):
        if self.cloud_client:
            self.cloud_client.send_telemetry(result)

    def detect(self, features: pd.DataFrame) -> Dict[str, Any]:
        start_time = datetime.now()
        
        if self.mode == "single_agent":
            if self.single_agent_name not in self.agents:
                return {"error": f"Agent {self.single_agent_name} not found."}
            agent = self.agents[self.single_agent_name]
            result = agent.predict(features)
            
            end_time = datetime.now()
            inference_time = (end_time - start_time).total_seconds()
            
            logger.info(f"Single Agent ({self.single_agent_name}) prediction: {result.prediction} - {result.label} (Score: {result.score})")
            
            output = {
                "mode": "single_agent",
                "final_label": result.label,
                "final_prediction": result.prediction,
                "score": result.score,
                "score_type": result.score_type,
                "agent_result": result.to_dict(),
                "timestamp": end_time.isoformat(),
                "inference_time_sec": inference_time
            }
            
            self._send_telemetry(output)
            return output
            
        elif self.mode == "collaborative":
            agent_results = []
            for name, agent in self.agents.items():
                res = agent.predict(features)
                agent_results.append(res)
                logger.info(f"Agent {name} predicted: {res.prediction} (Score: {res.score})")
                
            collab_result = self.collaborative_engine.evaluate(agent_results)
            
            end_time = datetime.now()
            inference_time = (end_time - start_time).total_seconds()
            
            if collab_result.get("status") == "success":
                logger.info(f"Collaborative decision: {collab_result['final_prediction']} - {collab_result['final_label']} (Weighted Score: {collab_result['weighted_score']})")
            else:
                logger.error(f"Collaborative decision failed: {collab_result.get('error')}")
                
            output = {
                "mode": "collaborative",
                "final_label": collab_result.get("final_label", "ERROR"),
                "final_prediction": collab_result.get("final_prediction", -1),
                "weighted_score": collab_result.get("weighted_score"),
                "agents": [r.to_dict() for r in agent_results],
                "collaboration_details": collab_result,
                "timestamp": end_time.isoformat(),
                "inference_time_sec": inference_time
            }
            
            self._send_telemetry(output)
            return output
        else:
            return {"error": f"Unknown mode: {self.mode}"}
