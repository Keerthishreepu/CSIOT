import pytest
import pandas as pd
import numpy as np
import os
import json
import yaml

from src.adaptive.drift_detector import DriftDetector
from src.adaptive.performance_monitor import PerformanceMonitor
from src.adaptive.adaptation_manager import AdaptationManager
from src.adaptive.candidate_trainer import CandidateTrainer

@pytest.fixture
def create_dummy_config(tmp_path):
    config = {
        'reference': {'sample_size': 100, 'random_state': 42},
        'drift': {'psi_moderate_threshold': 0.10, 'psi_high_threshold': 0.25, 'drift_feature_fraction_threshold': 0.20, 'ks_alpha': 0.05},
        'performance': {'f1_degradation_threshold': 0.02},
        'adaptation': {'enabled': True, 'validation_size': 0.20, 'random_state': 42, 'minimum_f1_improvement': 0.01, 'maximum_allowed_recall_drop': 0.01},
        'deployment': {'enabled': False}
    }
    config_path = tmp_path / "m6_adaptation.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    return str(config_path)

def test_test_dataset_rejection(create_dummy_config):
    detector = DriftDetector(create_dummy_config)
    with pytest.raises(ValueError, match="Test dataset MUST NEVER be used"):
        detector.check_test_file_exclusion("data/processed/test/test.parquet")

def test_psi_calculation(create_dummy_config):
    detector = DriftDetector(create_dummy_config)
    np.random.seed(42)
    ref = np.random.normal(0, 1, 1000)
    upd = np.random.normal(0, 1, 1000)
    psi = detector.calculate_psi(ref, upd)
    assert psi < 0.1
    
    upd2 = np.random.normal(2, 1, 1000)
    psi2 = detector.calculate_psi(ref, upd2)
    assert psi2 > 0.25

def test_deployment_remains_disabled(create_dummy_config):
    manager = AdaptationManager(create_dummy_config)
    assert manager.config['deployment']['enabled'] is False
