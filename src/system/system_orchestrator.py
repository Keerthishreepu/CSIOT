import logging
import yaml
import os
import uuid
import pandas as pd
from datetime import datetime
from typing import Dict, Any, List

from src.edge.edge_ids import EdgeIDS
from src.cloud.cloud_agent import CloudAgent
from src.adaptive.drift_detector import DriftDetector
from src.adaptive.performance_monitor import PerformanceMonitor
from src.adaptive.adaptation_manager import AdaptationManager
from src.adaptive.candidate_trainer import CandidateTrainer
from src.model_lifecycle.lifecycle_manager import LifecycleManager
from src.system.integration_result import IntegrationResult

logger = logging.getLogger(__name__)

class CloudClientWrapper:
    def __init__(self, cloud_agent: CloudAgent):
        self.cloud_agent = cloud_agent
        
    def send_telemetry(self, result: Dict[str, Any]):
        self.cloud_agent.receive_edge_telemetry(result)

class FullSystemOrchestrator:
    def __init__(self, config_path="configs/m8_integration.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.edge_ids = None
        self.cloud_agent = None
        self.drift_detector = None
        self.performance_monitor = None
        self.adaptation_manager = None
        self.candidate_trainer = None
        self.lifecycle_manager = None

    def initialize(self):
        logger.info("Initializing Full System Orchestrator...")
        
        self.cloud_agent = CloudAgent(telemetry_path="results/m8_telemetry_integration.jsonl")
        cloud_wrapper = CloudClientWrapper(self.cloud_agent)
        
        self.edge_ids = EdgeIDS(
            rf_model_path="models/edge/rf/random_forest_agent.joblib",
            lr_model_path="models/edge/lr/logistic_regression_agent.joblib",
            svm_model_path="models/edge/svm/svm_agent.joblib",
            imputer_path="models/preprocessing/m3_median_imputer.joblib",
            collab_config_path="configs/agent_performance.yaml",
            mode="collaborative",
            cloud_client=cloud_wrapper
        )
        
        m6_config = "configs/m6_adaptation.yaml"
        self.drift_detector = DriftDetector(m6_config)
        self.performance_monitor = PerformanceMonitor(m6_config)
        self.adaptation_manager = AdaptationManager(m6_config)
        self.candidate_trainer = CandidateTrainer(m6_config)
        
        m7_config = "configs/m7_model_lifecycle.yaml"
        self.lifecycle_manager = LifecycleManager(m7_config)
        self.lifecycle_manager.register_baseline_models()
        
        logger.info("Initialization complete.")

    def _validate_features(self, features: pd.DataFrame):
        expected_features = [
            "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
            "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
            "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count",
            "syn_count", "fin_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet",
            "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv",
            "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Variance"
        ]
        if len(features.columns) != 38:
            raise ValueError(f"Invalid feature count. Expected 38, got {len(features.columns)}")
        
        missing = [f for f in expected_features if f not in features.columns]
        if missing:
            raise ValueError(f"Missing expected features: {missing}")
            
        return features[expected_features]

    def process_event(self, features: pd.DataFrame, event_id: str = None) -> IntegrationResult:
        if event_id is None:
            event_id = str(uuid.uuid4())
            
        result = IntegrationResult(event_id=event_id, timestamp=datetime.now().isoformat())
        
        try:
            features = self._validate_features(features)
        except Exception as e:
            result.final_status = "ERROR"
            result.errors.append(str(e))
            return result
            
        edge_output = self.edge_ids.detect(features)
        
        if "error" in edge_output:
            result.final_status = "ERROR"
            result.errors.append(edge_output["error"])
            return result
            
        result.edge_results = edge_output.get("agents", [])
        result.collaborative_prediction = edge_output.get("final_prediction", -1)
        result.collaborative_label = edge_output.get("final_label", "ERROR")
        result.collaborative_score = edge_output.get("weighted_score", 0.0)
        
        result.cloud_recorded = True
        result.agent_status = self.cloud_agent.get_system_status()
            
        return result

    def process_batch(self, features_batch: pd.DataFrame) -> List[IntegrationResult]:
        results = []
        for i in range(len(features_batch)):
            single_row = features_batch.iloc[[i]]
            res = self.process_event(single_row)
            results.append(res)
        return results

    def run_adaptation_cycle(self) -> Dict[str, Any]:
        logger.info("Running adaptation cycle...")
        
        train_path = "data/processed/train/train.parquet"
        update_path = "data/processed/update/update.parquet"
        
        ref_df = self.drift_detector.get_reference_data(train_path)
        upd_df = pd.read_parquet(update_path)
        
        features = [c for c in upd_df.columns if c not in ['binary_label', 'Label', 'Number']]
        
        drift_metrics, drift_summary = self.drift_detector.detect_drift(ref_df, upd_df, features)
        
        model_paths = {
            'Random Forest': 'models/edge/rf/random_forest_agent.joblib',
            'Logistic Regression': 'models/edge/lr/logistic_regression_agent.joblib',
            'Linear SVM': 'models/edge/svm/svm_agent.joblib'
        }
        
        X_upd = upd_df[features]
        y_upd = upd_df['binary_label']
        
        imputer_path = 'models/preprocessing/m3_median_imputer.joblib'
        if os.path.exists(imputer_path):
            import joblib
            imputer = joblib.load(imputer_path)
            X_upd_proc = pd.DataFrame(imputer.transform(X_upd), columns=features, index=X_upd.index)
        else:
            X_upd_proc = X_upd
            
        perf_results = self.performance_monitor.evaluate_models(X_upd_proc, y_upd, model_paths)
        baseline_path = 'results/m3_model_metrics.csv'
        perf_comparison = self.performance_monitor.compare_with_baseline(perf_results, baseline_path)
        
        adaptation_required, reasons = self.adaptation_manager.evaluate_adaptation_trigger(drift_summary, perf_comparison)
        
        if not adaptation_required:
            return {
                "status": "NO_ADAPTATION_REQUIRED",
                "reasons": reasons
            }
            
        if not self.config['adaptive'].get('auto_train_candidate', False):
            return {
                "status": "ADAPTATION_TRIGGERED",
                "message": "Candidate training is disabled by config",
                "reasons": reasons
            }
            
        X_train, X_val, y_train, y_val = self.candidate_trainer.split_data(upd_df)
        X_t_p, X_v_p = self.candidate_trainer.preprocess_data(X_train, X_val, imputer_path)
        cand_metrics, trained_models = self.candidate_trainer.train_and_evaluate(X_t_p, y_train, X_v_p, y_val)
        
        self.candidate_trainer.save_candidates(trained_models)
        selected_candidate = self.adaptation_manager.select_candidate(cand_metrics, perf_results)
        
        pd.DataFrame(cand_metrics).to_csv('results/m6/candidate_model_metrics.csv', index=False)
        
        m7_res = self.lifecycle_manager.process_m6_candidates()
        self.lifecycle_manager.write_audit(m7_res)
        
        return {
            "status": "CANDIDATE_CREATED",
            "candidate_selected": selected_candidate,
            "m7_lifecycle_result": m7_res
        }

    def rollback_last_deployment(self, model_key: str, target_version: str):
        try:
            return self.lifecycle_manager.rollback_manager.rollback(model_key, target_version)
        except Exception as e:
            return "ROLLBACK_FAILED", str(e)

    def get_system_status(self) -> Dict[str, Any]:
        return {
            "edge": {
                "agents": list(self.edge_ids.agents.keys()) if self.edge_ids else [],
                "mode": self.edge_ids.mode if self.edge_ids else "unknown"
            },
            "cloud": self.cloud_agent.get_system_status() if self.cloud_agent else {},
            "adaptive": {
                "enabled": self.config['adaptive']['enabled']
            },
            "lifecycle": {
                "registry_versions": self.lifecycle_manager.registry.load_registry() if self.lifecycle_manager else {},
                "deployment_enabled": self.config['lifecycle']['deployment_enabled']
            },
            "overall_status": "READY"
        }

    def shutdown(self):
        logger.info("System orchestrator shutting down.")
