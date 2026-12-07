import json
import os
import yaml
from datetime import datetime

class ModelRegistry:
    def __init__(self, config_path="configs/m7_model_lifecycle.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.registry_path = self.config['registry']['path']
        self._initialize_registry()

    def _initialize_registry(self):
        if not os.path.exists(self.registry_path):
            os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
            empty_registry = {
                "rf": {"current_version": None, "versions": []},
                "lr": {"current_version": None, "versions": []},
                "svm": {"current_version": None, "versions": []}
            }
            with open(self.registry_path, 'w') as f:
                json.dump(empty_registry, f, indent=4)

    def load_registry(self):
        with open(self.registry_path, 'r') as f:
            return json.load(f)

    def save_registry(self, registry_data):
        with open(self.registry_path, 'w') as f:
            json.dump(registry_data, f, indent=4)

    def register_version(self, model_key: str, version: str, artifact_path: str, source: str, metrics: dict, parent_version=None, validation_status="PENDING", deployment_status="NOT_DEPLOYED"):
        registry = self.load_registry()
        
        if model_key not in registry:
            registry[model_key] = {"current_version": None, "versions": []}
            
        for v in registry[model_key]['versions']:
            if v['version'] == version:
                return v
                
        entry = {
            "model_name": model_key,
            "version": version,
            "artifact_path": artifact_path,
            "created_at": datetime.now().isoformat(),
            "source": source,
            "f1": metrics.get('f1', metrics.get('candidate_f1', 0.0)),
            "precision": metrics.get('precision', metrics.get('candidate_precision', 0.0)),
            "recall": metrics.get('recall', metrics.get('candidate_recall', 0.0)),
            "accuracy": metrics.get('accuracy', metrics.get('candidate_accuracy', 0.0)),
            "parent_version": parent_version,
            "validation_status": validation_status,
            "deployment_status": deployment_status
        }
        registry[model_key]['versions'].append(entry)
        
        if deployment_status == "ACTIVE":
            registry[model_key]['current_version'] = version
            
        self.save_registry(registry)
        return entry

    def update_status(self, model_key: str, version: str, validation_status=None, deployment_status=None):
        registry = self.load_registry()
        for v in registry[model_key]['versions']:
            if v['version'] == version:
                if validation_status:
                    v['validation_status'] = validation_status
                if deployment_status:
                    v['deployment_status'] = deployment_status
                if deployment_status == "ACTIVE":
                    registry[model_key]['current_version'] = version
                break
        self.save_registry(registry)

    def get_current_version(self, model_key: str):
        registry = self.load_registry()
        return registry[model_key].get('current_version')
        
    def get_version_details(self, model_key: str, version: str):
        registry = self.load_registry()
        for v in registry[model_key]['versions']:
            if v['version'] == version:
                return v
        return None
