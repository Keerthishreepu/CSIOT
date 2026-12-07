import pytest
import os
import tempfile
import pandas as pd
from typing import Dict, Any
from unittest.mock import MagicMock

from src.cloud.telemetry import TelemetryStore
from src.cloud.agent_registry import AgentRegistry
from src.cloud.cloud_agent import CloudAgent
from src.edge.cloud_client import CloudClient
from src.edge.edge_ids import EdgeIDS

# Ensure the features match M4 exactly for the mock to work correctly
FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
    "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
    "AVG", "Std", "Tot size", "IAT", "Variance"
]

@pytest.fixture
def temp_telemetry_file():
    fd, path = tempfile.mkstemp()
    os.close(fd)
    yield path
    os.remove(path)

def test_telemetry_store(temp_telemetry_file):
    store = TelemetryStore(storage_path=temp_telemetry_file)
    event = {"event_type": "detection", "prediction": 1}
    store.record_event(event)
    
    events = store.get_all_events()
    assert len(events) == 1
    assert events[0]["prediction"] == 1
    
    # check if saved to file
    with open(temp_telemetry_file, 'r') as f:
        lines = f.readlines()
        assert len(lines) == 1
        assert "detection" in lines[0]
        
    store.clear()
    assert len(store.get_all_events()) == 0

def test_agent_registry():
    registry = AgentRegistry()
    registry.update_agent_status("rf_agent", {"version": "1.0", "score": 0.95}, "active")
    
    status = registry.get_agent_status("rf_agent")
    assert status["status"] == "active"
    assert status["metadata"]["score"] == 0.95
    assert status["updates"] == 1
    
    registry.update_agent_status("rf_agent", {"version": "1.0", "score": 0.96}, "active")
    assert registry.get_agent_status("rf_agent")["updates"] == 2

def test_cloud_agent(temp_telemetry_file):
    agent = CloudAgent(telemetry_path=temp_telemetry_file)
    payload = {
        "final_label": "ATTACK",
        "agents": [
            {"agent": "rf", "prediction": 1, "score": 0.9, "status": "success"},
            {"agent": "lr", "prediction": 1, "score": 0.8, "status": "success"},
        ]
    }
    
    res = agent.receive_edge_telemetry(payload)
    assert res["status"] == "success"
    
    sys_status = agent.get_system_status()
    assert sys_status["total_events"] == 1
    assert sys_status["attacks_detected"] == 1
    assert sys_status["benign_detected"] == 0
    assert sys_status["agents_registered"] == 2
    
    assert "rf" in sys_status["agents_status"]
    assert "lr" in sys_status["agents_status"]

def test_cloud_agent_update_mechanism():
    agent = CloudAgent()
    agent.registry.update_agent_status("rf", {"version": "1.0"}, "active")
    
    res = agent.trigger_model_update("rf", "2.0")
    assert res["status"] == "pending"
    assert "2.0" in res["message"]
    
    res_fail = agent.trigger_model_update("unknown", "2.0")
    assert res_fail["status"] == "error"

def test_edge_cloud_integration(tmp_path):
    import yaml
    config = {
        "agents": {
            "rf": {"metric": 0.99, "metric_name": "f1"}
        },
        "collaboration": {
            "alpha": 0.6,
            "beta": 0.9,
            "metric": "f1"
        }
    }
    config_p = tmp_path / "config.yaml"
    config_p.write_text(yaml.dump(config))

    cloud_agent = CloudAgent()
    cloud_client = CloudClient(cloud_agent_instance=cloud_agent)
    
    edge_ids = EdgeIDS(
        rf_model_path="models/edge/rf/random_forest_agent.joblib",
        lr_model_path="models/edge/lr/logistic_regression_agent.joblib",
        svm_model_path="models/edge/svm/svm_agent.joblib",
        imputer_path="models/preprocessing/m3_median_imputer.joblib",
        collab_config_path=str(config_p),
        mode="single_agent",
        single_agent_name="rf",
        cloud_client=cloud_client
    )
    
    df = pd.DataFrame({f: [0.0] for f in FEATURES})
    res = edge_ids.detect(df)
    
    assert res["mode"] == "single_agent"
    
    sys_status = cloud_agent.get_system_status()
    assert sys_status["total_events"] == 1
    assert sys_status["agents_registered"] == 1
    assert "rf" in sys_status["agents_status"]
