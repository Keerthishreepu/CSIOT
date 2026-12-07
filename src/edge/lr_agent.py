import pandas as pd
import numpy as np
from src.edge.base_agent import BaseEdgeAgent
from src.edge.agent_result import AgentResult

class LogisticRegressionAgent(BaseEdgeAgent):
    def __init__(self, model_path: str, imputer_path: str):
        super().__init__(agent_name="lr", model_path=model_path, imputer_path=imputer_path)

    def predict(self, X: pd.DataFrame) -> AgentResult:
        try:
            if self.model is None or self.imputer is None:
                self.load()
                
            X_processed = self.preprocess(X)
            
            # Predict
            prediction = int(self.model.predict(X_processed)[0])
            label = "ATTACK" if prediction == 1 else "BENIGN"
            
            # Probabilities
            probas = self.model.predict_proba(X_processed)[0]
            score = float(probas[1]) if len(probas) > 1 else float(prediction)
            
            # Uncertainty: 1 - max(predicted_class_probability)
            uncertainty = 1.0 - float(np.max(probas))
            
            return AgentResult(
                agent=self.agent_name,
                prediction=prediction,
                label=label,
                score=score,
                score_type="probability",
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
