import pytest
import pandas as pd
import numpy as np
import os
import yaml
import json
from src.system.system_orchestrator import FullSystemOrchestrator

@pytest.fixture
def create_m8_config(tmp_path):
    config = {
        'system': {'name': "Cloud-Assisted Adaptive Multi-Agent IDS", 'version': "1.0", 'mode': "integration"},
        'edge': {'enabled': True, 'collaborative': True, 'alpha': 0.6, 'beta': 0.9},
        'cloud': {'telemetry_enabled': True, 'registry_enabled': True},
        'adaptive': {'enabled': True, 'auto_train_candidate': False, 'auto_deploy': False},
        'lifecycle': {'validation_enabled': True, 'deployment_enabled': False, 'rollback_enabled': True},
        'integration': {'batch_size': 50, 'random_seed': 42}
    }
    config_path = tmp_path / "m8_integration.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    return str(config_path)

@pytest.fixture
def orchestrator(create_m8_config):
    orch = FullSystemOrchestrator(create_m8_config)
    
    # Let's mock parts that read hard-coded paths if we want full isolation,
    # but the instructions say we can use existing dev models and M2 partitions
    # just not the final test set. So calling initialize is okay.
    orch.initialize()
    return orch
    
@pytest.fixture
def sample_features():
    features = [
        "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
        "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
        "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count",
        "syn_count", "fin_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet",
        "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv",
        "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Variance"
    ]
    np.random.seed(42)
    data = np.random.rand(1, 38)
    return pd.DataFrame(data, columns=features)

def test_initialization(orchestrator):
    status = orchestrator.get_system_status()
    assert "rf" in status["edge"]["agents"]
    assert "lr" in status["edge"]["agents"]
    assert "svm" in status["edge"]["agents"]
    assert status["overall_status"] == "READY"

def test_single_event(orchestrator, sample_features):
    result = orchestrator.process_event(sample_features, event_id="test-1")
    assert result.event_id == "test-1"
    assert result.final_status == "SUCCESS"
    assert len(result.edge_results) == 3
    assert result.collaborative_prediction in [0, 1]
    assert result.cloud_recorded is True

def test_feature_validation(orchestrator, sample_features):
    # Pass wrong feature count (37)
    bad_features = sample_features.drop(columns=["Rate"])
    result = orchestrator.process_event(bad_features)
    assert result.final_status == "ERROR"
    assert len(result.errors) > 0
    assert "Invalid feature count" in result.errors[0] or "Missing expected features" in result.errors[0]

def test_batch_processing(orchestrator, sample_features):
    batch = pd.concat([sample_features] * 10, ignore_index=True)
    results = orchestrator.process_batch(batch)
    assert len(results) == 10
    assert all(r.final_status == "SUCCESS" for r in results)
    
def test_agent_vs_final_decision(orchestrator, sample_features):
    result = orchestrator.process_event(sample_features)
    assert result.final_status == "SUCCESS"
    
    # Find individual agent predictions
    preds = [r["prediction"] for r in result.edge_results]
    assert all(p in [0, 1] for p in preds)
    assert result.collaborative_prediction in [0, 1]
    assert result.collaborative_label in ["ATTACK", "BENIGN"]

def test_cloud_registry(orchestrator, sample_features):
    orchestrator.process_event(sample_features)
    status = orchestrator.get_system_status()
    cloud_status = status["cloud"]
    assert cloud_status["total_events"] > 0
    assert "rf" in cloud_status["agents_status"]

def test_adaptation_cycle_no_trigger(orchestrator):
    # Normal adaptation cycle with no drift
    # Using existing config where auto_train_candidate = False
    result = orchestrator.run_adaptation_cycle()
    # Given the high F1 of current models and no drift, we expect NO_ADAPTATION_REQUIRED
    assert result["status"] == "NO_ADAPTATION_REQUIRED"

def test_lifecycle_integration(orchestrator):
    # We can mock a candidate being created or test the method behavior
    # For now, just confirm M7 validator is initialized
    assert orchestrator.lifecycle_manager is not None
    assert orchestrator.lifecycle_manager.validator is not None
    
def test_rollback_interface(orchestrator):
    status, msg = orchestrator.rollback_last_deployment("rf", "1.0")
    # Will likely fail because artifact backups don't exist in a fresh test
    assert status == "ROLLBACK_FAILED"

def test_final_test_set_protection(orchestrator):
    # Check that orchestrator's inner layers throw error if test.parquet is supplied
    with pytest.raises(Exception, match="(?i)test dataset"):
        orchestrator.drift_detector.get_reference_data("data/processed/test/test.parquet")
    
    with pytest.raises(Exception, match="(?i)test dataset"):
        orchestrator.lifecycle_manager.validator.assert_m7_data_safety("data/processed/test/test.parquet")
