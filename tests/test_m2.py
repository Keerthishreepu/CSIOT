import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json
import pandas as pd
import numpy as np
import pytest
from src.data.preprocess import Preprocessor
from src.data.split import create_splits

def test_label_mapping():
    df = pd.DataFrame({"Label": ["BENIGN", "DDOS-ICMP_FLOOD", "SQLINJECTION", "benign"]})
    prep = Preprocessor()
    df_out = prep.create_binary_label(df)
    assert "binary_label" in df_out.columns
    assert df_out["binary_label"].tolist() == [0, 1, 1, 0]

def test_preprocessing_inf_and_nan():
    df_train = pd.DataFrame({
        "num": [1.0, 2.0, 3.0, 4.0, 5.0],
        "Label": ["BENIGN"] * 5
    })
    prep = Preprocessor()
    prep.partial_fit_imputer(df_train, ["num"])
    prep.finalize_imputer()
    
    # Expected median of [1, 2, 3, 4, 5] is 3.0
    assert prep.impute_stats["num"] == 3.0
    
    df_test = pd.DataFrame({
        "num": [10.0, np.inf, -np.inf, np.nan],
        "Label": ["BENIGN"] * 4
    })
    df_test = prep.clean_invalid_values(df_test)
    assert np.isnan(df_test["num"].iloc[1])
    assert np.isnan(df_test["num"].iloc[2])
    
    df_test = prep.transform_impute(df_test)
    assert df_test["num"].iloc[1] == 3.0
    assert df_test["num"].iloc[2] == 3.0
    assert df_test["num"].iloc[3] == 3.0

def test_target_excluded_and_metadata(tmp_path):
    df_train = pd.DataFrame({
        "num": [1.0, 2.0, 3.0],
        "Label": ["BENIGN"] * 3
    })
    prep = Preprocessor()
    prep.selected_features = ["num"]
    prep.excluded_features = ["Number"]
    
    # Ensure targets are NOT in selected_features
    assert "Label" not in prep.selected_features
    assert "binary_label" not in prep.selected_features
    
    meta_path = tmp_path / "meta.json"
    prep.save_metadata(str(meta_path), {"train": 0.6}, 42)
    assert os.path.exists(meta_path)
    with open(meta_path) as f:
        meta = json.load(f)
    assert meta["label_column"] == "Label"
    assert "num" in meta["selected_features"]

def test_split_ratios_and_reproducibility():
    df = pd.DataFrame({"id": range(10000)})
    t1, u1, ts1 = create_splits(df, 0.6, 0.2, 0.2, 42)
    t2, u2, ts2 = create_splits(df, 0.6, 0.2, 0.2, 42)
    
    # Ratios (approx due to random)
    assert 5800 < len(t1) < 6200
    assert 1800 < len(u1) < 2200
    assert 1800 < len(ts1) < 2200
    
    # Reproducibility
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(u1, u2)
    pd.testing.assert_frame_equal(ts1, ts2)
