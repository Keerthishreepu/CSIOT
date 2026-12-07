import os
import shutil
import json
import yaml
from datetime import datetime
from src.model_lifecycle.registry import ModelRegistry

class DeploymentManager:
    def __init__(self, config_path="configs/m7_model_lifecycle.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.history_path = self.config['history']['deployment_path']
        self.registry = ModelRegistry(config_path)

    def record_history(self, record):
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
        history = []
        if os.path.exists(self.history_path):
            with open(self.history_path, 'r') as f:
                history = json.load(f)
        history.append(record)
        with open(self.history_path, 'w') as f:
            json.dump(history, f, indent=4)

    def _get_active_path(self, model_key):
        mapping = {
            "rf": "models/edge/rf/random_forest_agent.joblib",
            "lr": "models/edge/lr/logistic_regression_agent.joblib",
            "svm": "models/edge/svm/svm_agent.joblib"
        }
        return mapping.get(model_key)

    def deploy(self, model_key: str, candidate_version: str):
        if not self.config['deployment']['enabled']:
            return "NOT_DEPLOYED", "Deployment disabled in config"
            
        cand_details = self.registry.get_version_details(model_key, candidate_version)
        if not cand_details:
            return "FAILED", "Candidate version not found in registry"
            
        if cand_details['validation_status'] != "PASSED":
            return "REJECTED", "Candidate validation did not pass"
            
        curr_version = self.registry.get_current_version(model_key)
        
        target_active_path = self._get_active_path(model_key)
        if not target_active_path:
            return "FAILED", "Invalid model key"
            
        cand_path = cand_details['artifact_path']
        if not os.path.exists(cand_path):
            return "FAILED", "Candidate artifact missing"
            
        deployment_path = cand_path
        if self.config['deployment'].get('create_versioned_artifacts', True):
            deployment_dir = f"models/deployed/{model_key}/v{candidate_version}"
            os.makedirs(deployment_dir, exist_ok=True)
            filename = os.path.basename(cand_path)
            deployment_path = os.path.join(deployment_dir, filename)
            shutil.copy2(cand_path, deployment_path)
            
            # Back up current version if it exists and has an artifact
            if curr_version:
                curr_details = self.registry.get_version_details(model_key, curr_version)
                if curr_details and os.path.exists(target_active_path):
                    backup_dir = f"models/deployed/{model_key}/v{curr_version}"
                    os.makedirs(backup_dir, exist_ok=True)
                    backup_path = os.path.join(backup_dir, os.path.basename(target_active_path))
                    if not os.path.exists(backup_path): # Only copy if not backed up yet
                        shutil.copy2(target_active_path, backup_path)
                        
        if curr_version:
            self.registry.update_status(model_key, curr_version, deployment_status="INACTIVE")
            
        os.makedirs(os.path.dirname(target_active_path), exist_ok=True)
        shutil.copy2(deployment_path, target_active_path)
        
        self.registry.update_status(model_key, candidate_version, deployment_status="ACTIVE")
        
        record = {
            "timestamp": datetime.now().isoformat(),
            "model_name": model_key,
            "previous_version": curr_version,
            "candidate_version": candidate_version,
            "validation_status": cand_details['validation_status'],
            "deployment_status": "DEPLOYED",
            "reason": "Candidate validated and deployment enabled",
            "artifact_path": deployment_path
        }
        self.record_history(record)
        return "DEPLOYED", "Successfully deployed"
