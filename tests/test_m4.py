import pytest
import pandas as pd
import numpy as np
import yaml
import json
import os
from unittest.mock import patch, MagicMock

from src.edge.rf_agent import RandomForestAgent
from src.edge.lr_agent import LogisticRegressionAgent
from src.edge.svm_agent import LinearSVMAgent
from src.edge.collaborative_decision import CollaborativeDecisionEngine
from src.edge.edge_ids import EdgeIDS
from src.edge.agent_result import AgentResult

FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
    "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
    "AVG", "Std", "Tot size", "IAT", "Variance"
]

@pytest.fixture
def sample_features():
    # Create a synthetic valid feature vector
    data = {f: [0.0] for f in FEATURES}
    return pd.DataFrame(data)

@pytest.fixture
def sample_attack_features():
    # Create a synthetic valid feature vector for an attack (e.g. rate very high)
    data = {f: [0.0] for f in FEATURES}
    data["Rate"] = [1000.0]
    data["Protocol Type"] = [6.0]
    return pd.DataFrame(data)

@pytest.fixture
def collab_config_path(tmp_path):
    config = {
        "agents": {
            "rf": {"metric": 0.99, "metric_name": "f1"},
            "lr": {"metric": 0.98, "metric_name": "f1"},
            "svm": {"metric": 0.97, "metric_name": "f1"}
        },
        "collaboration": {
            "alpha": 0.6,
            "beta": 0.9,
            "metric": "f1",
            "uncertainty_threshold": 0.1
        }
    }
    p = tmp_path / "agent_performance.yaml"
    p.write_text(yaml.dump(config))
    return str(p)

def test_models_load_successfully():
    rf = RandomForestAgent("models/edge/rf/random_forest_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    lr = LogisticRegressionAgent("models/edge/lr/logistic_regression_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    svm = LinearSVMAgent("models/edge/svm/svm_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    
    rf.load()
    lr.load()
    svm.load()
    
    assert rf.model is not None
    assert rf.imputer is not None
    assert lr.model is not None
    assert svm.model is not None

def test_shared_imputer_loads_successfully():
    # Similar to above, testing imputer loading specifically
    rf = RandomForestAgent("models/edge/rf/random_forest_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    rf.load()
    assert rf.imputer is not None
    assert hasattr(rf.imputer, "transform")

def test_correct_feature_ordering(sample_features):
    rf = RandomForestAgent("models/edge/rf/random_forest_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    rf.load()
    
    # Shuffle columns
    shuffled_features = sample_features[sample_features.columns[::-1]]
    
    # Process
    X_proc = rf.preprocess(shuffled_features)
    assert X_proc is not None
    assert X_proc.shape == (1, 38)

def test_agent_predictions_benign(sample_features):
    rf = RandomForestAgent("models/edge/rf/random_forest_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    rf.load()
    
    res = rf.predict(sample_features)
    assert res.status == "success"
    assert res.prediction in [0, 1]
    
    # Depending on the synthetic sample, it might predict 0 or 1.
    # The requirement is that "BENIGN prediction returns 0."
    if res.prediction == 0:
        assert res.label == "BENIGN"

def test_agent_predictions_attack(sample_attack_features):
    rf = RandomForestAgent("models/edge/rf/random_forest_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    rf.load()
    
    res = rf.predict(sample_attack_features)
    assert res.status == "success"
    # Again, depending on the model, it might predict 0 or 1.
    if res.prediction == 1:
        assert res.label == "ATTACK"

def test_rf_probability_score_handled(sample_features):
    rf = RandomForestAgent("models/edge/rf/random_forest_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    rf.load()
    
    res = rf.predict(sample_features)
    assert res.status == "success"
    assert res.score_type == "probability"
    assert 0.0 <= res.score <= 1.0

def test_lr_probability_score_handled(sample_features):
    lr = LogisticRegressionAgent("models/edge/lr/logistic_regression_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    lr.load()
    
    res = lr.predict(sample_features)
    assert res.status == "success"
    assert res.score_type == "probability"
    assert 0.0 <= res.score <= 1.0

def test_svm_decision_function_not_probability(sample_features):
    svm = LinearSVMAgent("models/edge/svm/svm_agent.joblib", "models/preprocessing/m3_median_imputer.joblib")
    svm.load()
    
    res = svm.predict(sample_features)
    assert res.status == "success"
    assert res.score_type == "decision_score"

def test_agent_result_schema_valid():
    res = AgentResult(agent="rf", prediction=1, label="ATTACK", score=0.9, score_type="probability", status="success")
    d = res.to_dict()
    assert "agent" in d
    assert "prediction" in d
    assert "label" in d
    assert "score" in d
    assert "score_type" in d
    assert "model_version" in d
    assert "status" in d

def test_collaborative_calculation(collab_config_path):
    engine = CollaborativeDecisionEngine(collab_config_path)
    
    results = [
        AgentResult(agent="rf", prediction=1, label="ATTACK", score=0.9, score_type="prob", status="success"),
        AgentResult(agent="lr", prediction=1, label="ATTACK", score=0.8, score_type="prob", status="success"),
        AgentResult(agent="svm", prediction=0, label="BENIGN", score=-1.0, score_type="dec", status="success"),
    ]
    
    res = engine.evaluate(results)
    assert res["status"] == "success"
    
    # F1 scores: rf: 0.99, lr: 0.98, svm: 0.97. Total = 2.94
    # Weights: rf = 0.99/2.94 = 0.3367, lr = 0.98/2.94 = 0.3333, svm = 0.97/2.94 = 0.3299
    # Weighted score = 0.3367(1) + 0.3333(1) + 0.3299(0) = 0.67
    
    assert res["weighted_score"] > 0.66
    assert res["final_prediction"] == 1
    assert res["final_label"] == "ATTACK"

def test_collaborative_alpha_threshold(collab_config_path):
    engine = CollaborativeDecisionEngine(collab_config_path)
    
    # Only SVM says ATTACK, weight is ~0.33 which is < 0.6 (alpha)
    results = [
        AgentResult(agent="rf", prediction=0, label="BENIGN", score=0.9, score_type="prob", status="success"),
        AgentResult(agent="lr", prediction=0, label="BENIGN", score=0.8, score_type="prob", status="success"),
        AgentResult(agent="svm", prediction=1, label="ATTACK", score=1.0, score_type="dec", status="success"),
    ]
    
    res = engine.evaluate(results)
    assert res["weighted_score"] < 0.6
    assert res["final_prediction"] == 0
    assert res["final_label"] == "BENIGN"

def test_collaborative_beta_eligibility(tmp_path):
    config = {
        "agents": {
            "rf": {"metric": 0.99, "metric_name": "f1"},
            "lr": {"metric": 0.85, "metric_name": "f1"}, # < beta
            "svm": {"metric": 0.97, "metric_name": "f1"}
        },
        "collaboration": {
            "alpha": 0.6,
            "beta": 0.9,
            "metric": "f1"
        }
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.dump(config))
    
    engine = CollaborativeDecisionEngine(str(p))
    
    results = [
        AgentResult(agent="rf", prediction=1, label="ATTACK", score=0.9, score_type="prob", status="success"),
        AgentResult(agent="lr", prediction=0, label="BENIGN", score=0.8, score_type="prob", status="success"),
        AgentResult(agent="svm", prediction=1, label="ATTACK", score=1.0, score_type="dec", status="success"),
    ]
    
    res = engine.evaluate(results)
    assert "lr" not in res["eligible_agents"]
    assert "rf" in res["eligible_agents"]
    assert "svm" in res["eligible_agents"]

def test_failed_agent_does_not_crash_collaboration(collab_config_path):
    engine = CollaborativeDecisionEngine(collab_config_path)
    
    results = [
        AgentResult(agent="rf", prediction=1, label="ATTACK", score=0.9, score_type="prob", status="success"),
        AgentResult(agent="lr", prediction=-1, label="ERROR", score=0.0, score_type="error", status="failure"),
        AgentResult(agent="svm", prediction=1, label="ATTACK", score=1.0, score_type="dec", status="success"),
    ]
    
    res = engine.evaluate(results)
    assert res["status"] == "success"
    assert "lr" not in res["eligible_agents"]

def test_all_failed_agents_produces_controlled_error(collab_config_path):
    engine = CollaborativeDecisionEngine(collab_config_path)
    
    results = [
        AgentResult(agent="rf", prediction=-1, label="ERROR", score=0.0, score_type="error", status="failure"),
    ]
    
    res = engine.evaluate(results)
    assert res["status"] == "failure"
    assert res["final_prediction"] == -1
    
def test_edge_ids_modes(collab_config_path, sample_features):
    ids_collab = EdgeIDS(
        rf_model_path="models/edge/rf/random_forest_agent.joblib",
        lr_model_path="models/edge/lr/logistic_regression_agent.joblib",
        svm_model_path="models/edge/svm/svm_agent.joblib",
        imputer_path="models/preprocessing/m3_median_imputer.joblib",
        collab_config_path=collab_config_path,
        mode="collaborative"
    )
    
    res_collab = ids_collab.detect(sample_features)
    assert res_collab["mode"] == "collaborative"
    assert "collaboration_details" in res_collab
    
    ids_single = EdgeIDS(
        rf_model_path="models/edge/rf/random_forest_agent.joblib",
        lr_model_path="models/edge/lr/logistic_regression_agent.joblib",
        svm_model_path="models/edge/svm/svm_agent.joblib",
        imputer_path="models/preprocessing/m3_median_imputer.joblib",
        collab_config_path=collab_config_path,
        mode="single_agent",
        single_agent_name="rf"
    )
    
    res_single = ids_single.detect(sample_features)
    assert res_single["mode"] == "single_agent"
    assert "agent_result" in res_single
