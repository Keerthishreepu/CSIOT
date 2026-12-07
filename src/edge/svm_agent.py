import pandas as pd
import numpy as np
from src.edge.base_agent import BaseEdgeAgent
from src.edge.agent_result import AgentResult

class LinearSVMAgent(BaseEdgeAgent):
    def __init__(self, model_path: str, imputer_path: str):
        super().__init__(agent_name="svm", model_path=model_path, imputer_path=imputer_path)

    def predict(self, X: pd.DataFrame) -> AgentResult:
        try:
            if self.model is None or self.imputer is None:
                self.load()
                
            X_processed = self.preprocess(X)
            
            # Predict
            prediction = int(self.model.predict(X_processed)[0])
            label = "ATTACK" if prediction == 1 else "BENIGN"
            
            # Decision function for LinearSVC
            decision_scores = self.model.decision_function(X_processed)
            score = float(decision_scores[0])
            
            # Uncertainty based on magnitude of decision function
            uncertainty = 1.0 / (1.0 + abs(score))
            
            return AgentResult(
                agent=self.agent_name,
                prediction=prediction,
                label=label,
                score=score,
                score_type="decision_score",
                status="success",
                uncertainty=uncertainty
            )
        except Exception as e:
            return AgentResult(
                agent=self.agent_name,
                prediction=-1,
                label="ERROR",
                score=0.0,
                score_type="error",
                status="failure",
                error_message=str(e)
            )
