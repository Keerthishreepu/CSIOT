import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import yaml
import pytest
import pandas as pd
from scripts.analyze_dataset import run_analysis

def test_config_loading():
    config_path = "configs/config.yaml"
    assert os.path.exists(config_path), "Config file does not exist."
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    assert config["seed"] == 42
    assert config["cloud"]["enabled"] is True
    assert len(config["agents"]) == 3

def test_dataset_path():
    data_dir = "data/raw"
    assert os.path.exists(data_dir), "Raw dataset directory does not exist."
    # We expect some CSV files to be present, or we can just check if it's a dir
    assert os.path.isdir(data_dir)

def test_analyze_dataset_fixture(tmp_path):
    # Create a small CSV fixture
    fixture_dir = tmp_path / "raw"
    fixture_dir.mkdir()
    
    df = pd.DataFrame({
        "feature1": [1.0, 2.0, 3.0, float('inf'), 5.0],
        "feature2": [1, 1, 1, 1, 1], # constant
        "label": ["benign", "attack_A", "attack_B", "benign", "attack_A"]
    })
    df.to_csv(fixture_dir / "fixture.csv", index=False)
    
    out_json = tmp_path / "res.json"
    out_csv = tmp_path / "res.csv"
    out_md = tmp_path / "res.md"
    
    run_analysis(str(fixture_dir), str(out_json), str(out_csv), str(out_md))
    
    assert os.path.exists(out_json)
    assert os.path.exists(out_csv)
    assert os.path.exists(out_md)
    
    import json
    with open(out_json, "r") as f:
        res = json.load(f)
    
    assert res["dataset_files"] == 1
    assert res["total_rows"] == 5
    assert "feature2" in res["constant_columns"]
    assert res["benign_samples"] == 2
    assert res["attack_samples"] == 3
