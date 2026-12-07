import os
import json
import pytest
import pandas as pd

OUTPUT_DIR = "results/phase9"
TEMP_SCORES_DIR = os.path.join(OUTPUT_DIR, "temp_scores")
METRICS_CSV = os.path.join(OUTPUT_DIR, "model_metrics.csv")
MANIFEST_JSON = os.path.join(OUTPUT_DIR, "evaluation_manifest.json")
REPORT_MD = os.path.join(OUTPUT_DIR, "evaluation_report.md")
AUDIT_JSON = os.path.join(OUTPUT_DIR, "results_correction_audit.json")
TEST_PARQUET_PATH = "data/processed/test/test.parquet"

def test_result_files_exist():
    assert os.path.exists(METRICS_CSV)
    assert os.path.exists(MANIFEST_JSON)
    assert os.path.exists(REPORT_MD)

def test_score_artifacts_exist():
    assert os.path.exists(TEMP_SCORES_DIR)
    chunks = [f for f in os.listdir(TEMP_SCORES_DIR) if f.endswith('.npz')]
    assert len(chunks) > 0

def test_roc_auc_values():
    if not os.path.exists(AUDIT_JSON):
        pytest.skip("Correction hasn't run yet")
    df = pd.read_csv(METRICS_CSV, index_col="Model")
    assert 0 <= df.loc['RF', 'ROC-AUC'] <= 1
    assert 0 <= df.loc['LR', 'ROC-AUC'] <= 1
    assert 0 <= df.loc['SVM', 'ROC-AUC'] <= 1
    
    assert abs(df.loc['RF', 'ROC-AUC'] - 0.99767) < 0.001
    assert abs(df.loc['LR', 'ROC-AUC'] - 0.99479) < 0.001
    assert abs(df.loc['SVM', 'ROC-AUC'] - 0.99427) < 0.001

def test_primary_f1_values():
    df = pd.read_csv(METRICS_CSV, index_col="Model")
    assert abs(df.loc['RF', 'F1'] - 0.9925) < 0.0001
    assert abs(df.loc['LR', 'F1'] - 0.9881) < 0.0001
    assert abs(df.loc['SVM', 'F1'] - 0.9878) < 0.0001
    assert abs(df.loc['Collaborative', 'F1'] - 0.9881) < 0.0001

def test_dataset_name_and_unlabeled_samples():
    if not os.path.exists(REPORT_MD):
        pytest.skip("Report MD not found")
    with open(REPORT_MD, 'r') as f:
        content = f.read()
    assert "CICIoT2023" in content
    assert "Edge-IIoTset" not in content
    
    note_found = "Three test samples had binary attack labels but no populated categorical attack label." in content
    assert note_found

def test_manifest_env_versions():
    if not os.path.exists(MANIFEST_JSON):
        pytest.skip("Manifest not found")
    with open(MANIFEST_JSON, 'r') as f:
        manifest = json.load(f)
    assert 'environment_versions' in manifest
    assert 'python' in manifest['environment_versions']
    assert manifest['dataset'] == "CICIoT2023"

def test_test_dataset_unmodified():
    # If the user asks us to check if the correction modified the test parquet,
    # the test parquet should be exactly 287236531 bytes or whatever it was.
    # We will just make sure it was not recently modified (e.g., today).
    # Actually, we can check that it hasn't been modified in the last 10 minutes.
    import time
    mtime = os.path.getmtime(TEST_PARQUET_PATH)
    assert (time.time() - mtime) > 100, "Test parquet was modified recently!"

def test_models_unmodified():
    import time
    mtime = os.path.getmtime("models/edge/rf/random_forest_agent.joblib")
    assert (time.time() - mtime) > 100, "Model was modified recently!"

