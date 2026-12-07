import os
import shutil
import json
import yaml
from datetime import datetime
from src.model_lifecycle.registry import ModelRegistry

class RollbackManager:
    def __init__(self, config_path="configs/m7_model_lifecycle.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.history_path = self.config['history']['rollback_path']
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

    def rollback(self, model_key: str, target_version: str):
        if not self.config['rollback']['enabled']:
            return "ROLLBACK_FAILED", "Rollback disabled in config"
            
        curr_version = self.registry.get_current_version(model_key)
        if not curr_version:
            return "ROLLBACK_FAILED", "No active version found"
            
        target_details = self.registry.get_version_details(model_key, target_version)
        if not target_details:
            return "ROLLBACK_FAILED", f"Target version {target_version} not found in registry"
            
        target_path = target_details.get('artifact_path')
        
        backup_dir = f"models/deployed/{model_key}/v{target_version}"
        backup_filename = os.path.basename(self._get_active_path(model_key))
        backup_path = os.path.join(backup_dir, backup_filename)
        
        if os.path.exists(backup_path):
            target_path = backup_path
            
        if not target_path or not os.path.exists(target_path):
            record = {
                "timestamp": datetime.now().isoformat(),
                "model_name": model_key,
                "from_version": curr_version,
                "to_version": target_version,
                "reason": "Artifact missing",
                "status": "ROLLBACK_FAILED"
            }
            self.record_history(record)
            return "ROLLBACK_FAILED", f"Target artifact missing for version {target_version}"
            
        active_path = self._get_active_path(model_key)
        shutil.copy2(target_path, active_path)
        
        self.registry.update_status(model_key, curr_version, deployment_status="ROLLED_BACK")
        self.registry.update_status(model_key, target_version, deployment_status="ACTIVE")
        
        record = {
            "timestamp": datetime.now().isoformat(),
            "model_name": model_key,
            "from_version": curr_version,
            "to_version": target_version,
            "reason": "Requested rollback",
            "status": "SUCCESS"
        }
        self.record_history(record)
        
        return "SUCCESS", "Successfully rolled back"
