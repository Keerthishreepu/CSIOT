from abc import ABC, abstractmethod
import joblib
import pandas as pd
import numpy as np
from src.edge.agent_result import AgentResult

class BaseEdgeAgent(ABC):
    def __init__(self, agent_name: str, model_path: str, imputer_path: str):
        self.agent_name = agent_name
        self.model_path = model_path
        self.imputer_path = imputer_path
        self.model = None
        self.imputer = None
        
        # Define the exact 38 M3 features required in order
        self.features = [
            "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
            "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
            "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
            "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
            "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
            "AVG", "Std", "Tot size", "IAT", "Variance"
        ]

    def load(self):
        try:
            self.model = joblib.load(self.model_path)
            self.imputer = joblib.load(self.imputer_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load model or imputer for {self.agent_name}: {e}")

    def preprocess(self, X: pd.DataFrame) -> np.ndarray:
        # Validate features
        missing_features = [f for f in self.features if f not in X.columns]
        if missing_features:
            raise ValueError(f"Missing features in input: {missing_features}")
        
        X_ordered = X[self.features]
        # Only transform, never fit
        X_imputed = self.imputer.transform(X_ordered)
        return X_imputed

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> AgentResult:
        pass
