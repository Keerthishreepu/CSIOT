import os
import yaml
import json
import pandas as pd
import numpy as np
from src.data.loader import get_csv_files
from src.data.preprocess import Preprocessor
from src.data.split import create_splits
import pyarrow as pa
import pyarrow.parquet as pq

def run_pipeline():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    data_dir = "data/raw"
    csv_files = get_csv_files(data_dir)
    
    seed = config["data"]["random_seed"]
    train_ratio = config["data"]["train_ratio"]
    update_ratio = config["data"]["update_ratio"]
    test_ratio = config["data"]["test_ratio"]
    label_col = config["data"]["label_column"]
    binary_col = config["data"]["binary_label_column"]
    
    preprocessor = Preprocessor(label_col=label_col, binary_col=binary_col)
    
    preprocessor.excluded_features = ["Number"]
    
    print("Pass 1: Sampling for imputer fit...")
    for file in csv_files:
        df_sample = pd.read_csv(file, nrows=10000, low_memory=False)
        df_train_sample, _, _ = create_splits(df_sample, train_ratio, update_ratio, test_ratio, seed)
        df_train_sample = preprocessor.clean_invalid_values(df_train_sample)
        
        num_cols = df_train_sample.select_dtypes(include=[np.number]).columns.tolist()
        preprocessor.partial_fit_imputer(df_train_sample, num_cols)
        if len(preprocessor._train_sample_buffer) >= preprocessor._max_sample_size:
            break
            
    preprocessor.finalize_imputer()
    print("Imputer fitted.")
    
    os.makedirs("data/processed/train", exist_ok=True)
    os.makedirs("data/processed/update", exist_ok=True)
    os.makedirs("data/processed/test", exist_ok=True)
    
    train_writer = None
    update_writer = None
    test_writer = None
    
    stats = {
        "train": {"total": 0, "benign": 0, "attack": 0, "categories": {}},
        "update": {"total": 0, "benign": 0, "attack": 0, "categories": {}},
        "test": {"total": 0, "benign": 0, "attack": 0, "categories": {}}
    }
    
    print("Pass 2: Processing and splitting...")
    chunk_idx = 0
    for file in csv_files:
        print(f"Processing {os.path.basename(file)}...")
        chunk_iter = pd.read_csv(file, chunksize=250000, low_memory=False)
        for chunk in chunk_iter:
            chunk = preprocessor.clean_invalid_values(chunk)
            chunk = preprocessor.create_binary_label(chunk)
            chunk = preprocessor.transform_impute(chunk)
            
            cols_to_keep = [c for c in chunk.columns if c not in preprocessor.excluded_features]
            chunk = chunk[cols_to_keep]
            preprocessor.selected_features = cols_to_keep
            
            # Unify schema by casting all numerical cols to float64 (except binary_label)
            for c in cols_to_keep:
                if c != binary_col and c != label_col:
                    chunk[c] = chunk[c].astype(np.float64)
            chunk[binary_col] = chunk[binary_col].astype(np.int32)

            
            c_train, c_update, c_test = create_splits(chunk, train_ratio, update_ratio, test_ratio, seed + chunk_idx)
            chunk_idx += 1
            
            splits_info = [
                ("train", c_train, "data/processed/train/train.parquet"),
                ("update", c_update, "data/processed/update/update.parquet"),
                ("test", c_test, "data/processed/test/test.parquet")
            ]
            
            for split_name, c_split, path in splits_info:
                if len(c_split) > 0:
                    stats[split_name]["total"] += len(c_split)
                    stats[split_name]["benign"] += int((c_split[binary_col] == 0).sum())
                    stats[split_name]["attack"] += int((c_split[binary_col] == 1).sum())
                    
                    val_counts = c_split[label_col].value_counts().to_dict()
                    for k, v in val_counts.items():
                        stats[split_name]["categories"][k] = stats[split_name]["categories"].get(k, 0) + int(v)
                        
                    table = pa.Table.from_pandas(c_split, preserve_index=False)
                    
                    if split_name == "train":
                        if train_writer is None: train_writer = pq.ParquetWriter(path, table.schema)
                        train_writer.write_table(table)
                    elif split_name == "update":
                        if update_writer is None: update_writer = pq.ParquetWriter(path, table.schema)
                        update_writer.write_table(table)
                    elif split_name == "test":
                        if test_writer is None: test_writer = pq.ParquetWriter(path, table.schema)
                        test_writer.write_table(table)

    if train_writer: train_writer.close()
    if update_writer: update_writer.close()
    if test_writer: test_writer.close()
    
    print("Pass 2 complete.")
    
    preprocessor.save_metadata(
        "data/processed/preprocessing_metadata.json",
        {"train": train_ratio, "update": update_ratio, "test": test_ratio},
        seed
    )
    
    with open("results/split_statistics.json", "w") as f:
        json.dump(stats, f, indent=4)
        
    stats_df = pd.DataFrame([
        {"split": k, "total": v["total"], "benign": v["benign"], "attack": v["attack"]}
        for k, v in stats.items()
    ])
    stats_df.to_csv("results/split_statistics.csv", index=False)
    print("Metadata and stats saved.")

if __name__ == "__main__":
    run_pipeline()
