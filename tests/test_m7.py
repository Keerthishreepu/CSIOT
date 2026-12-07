import pytest
import os
import json
import yaml
import shutil
import pandas as pd
from src.model_lifecycle.registry import ModelRegistry
from src.model_lifecycle.validator import ModelValidator
from src.model_lifecycle.deployment_manager import DeploymentManager
from src.model_lifecycle.rollback_manager import RollbackManager
from src.model_lifecycle.lifecycle_manager import LifecycleManager

@pytest.fixture
def create_dummy_config(tmp_path):
    config = {
        'validation': {
            'primary_metric': 'f1',
            'minimum_f1_improvement': 0.01,
            'maximum_allowed_recall_drop': 0.01,
            'maximum_allowed_precision_drop': 0.01,
            'minimum_candidate_f1': 0.90
        },
        'deployment': {
            'enabled': False,
            'create_versioned_artifacts': True
        },
        'rollback': {
            'enabled': True
        },
        'safety': {
            'reject_test_dataset': True
        },
        'registry': {
            'path': str(tmp_path / "registry.json")
        },
        'history': {
            'deployment_path': str(tmp_path / "deployment_history.json"),
            'rollback_path': str(tmp_path / "rollback_history.json")
        },
        'random_state': 42
    }
    config_path = tmp_path / "m7_model_lifecycle.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    return str(config_path)

def test_registry_initialization(create_dummy_config):
    registry = ModelRegistry(create_dummy_config)
    data = registry.load_registry()
    assert "rf" in data
    assert "lr" in data
    assert "svm" in data
    assert data["rf"]["current_version"] is None

def test_baseline_registration(create_dummy_config):
    manager = LifecycleManager(create_dummy_config)
    manager.register_baseline_models()
    assert manager.registry.get_current_version("rf") == "1.0"
    
def test_test_dataset_rejection(create_dummy_config):
    validator = ModelValidator(create_dummy_config)
    with pytest.raises(RuntimeError, match="M7 cannot use the final test dataset"):
        validator.assert_m7_data_safety("data/processed/test/test.parquet")

def test_candidate_validation(create_dummy_config):
    validator = ModelValidator(create_dummy_config)
    cand_metrics = {'candidate_f1': 0.95, 'candidate_recall': 0.90, 'candidate_precision': 0.90}
    curr_metrics = {'f1': 0.93, 'recall': 0.90, 'precision': 0.90}
    passed, reasons = validator.validate_candidate(cand_metrics, curr_metrics)
    assert passed
    assert "All deployment criteria met" in reasons[-1]
    
    cand_metrics_bad = {'candidate_f1': 0.93, 'candidate_recall': 0.90, 'candidate_precision': 0.90}
    passed_bad, _ = validator.validate_candidate(cand_metrics_bad, curr_metrics)
    assert not passed_bad
    
def test_deployment_disabled(create_dummy_config):
    manager = DeploymentManager(create_dummy_config)
    status, msg = manager.deploy("rf", "1.1")
    assert status == "NOT_DEPLOYED"
    assert "Deployment disabled" in msg
    
def test_rollback_no_active_version(create_dummy_config):
    manager = RollbackManager(create_dummy_config)
    status, msg = manager.rollback("rf", "1.0")
    assert status == "ROLLBACK_FAILED"
