import os
import glob
import json
import pandas as pd
import numpy as np

def run_analysis(data_dir, out_json, out_csv, out_md):
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    total_size = 0
    file_stats = []
    
    total_rows = 0
    all_columns = []
    dtypes = {}
    missing_counts = {}
    inf_counts = {}
    
    label_counts = {}
    min_vals = {}
    max_vals = {}
    
    print(f"Found {len(csv_files)} CSV files in {data_dir}")
    
    for idx, file in enumerate(csv_files):
        size = os.path.getsize(file)
        total_size += size
        
        print(f"Processing {idx+1}/{len(csv_files)}: {os.path.basename(file)} ({(size / 1024 / 1024):.2f} MB)")
        file_rows = 0
        
        try:
            chunk_iter = pd.read_csv(file, chunksize=250000, low_memory=False)
            for chunk in chunk_iter:
                file_rows += len(chunk)
                
                if not all_columns:
                    all_columns = list(chunk.columns)
                    for col in all_columns:
                        dtypes[col] = str(chunk[col].dtype)
                        missing_counts[col] = 0
                        inf_counts[col] = 0
                        if pd.api.types.is_numeric_dtype(chunk[col]):
                            min_vals[col] = float('inf')
                            max_vals[col] = float('-inf')
                
                missing_counts_chunk = chunk.isnull().sum()
                for col in all_columns:
                    missing_counts[col] += int(missing_counts_chunk.get(col, 0))
                    
                    if pd.api.types.is_numeric_dtype(chunk[col]):
                        inf_c = np.isinf(chunk[col]).sum()
                        inf_counts[col] += int(inf_c)
                        
                        c_min = chunk[col].min()
                        c_max = chunk[col].max()
                        if not np.isnan(c_min) and c_min < min_vals[col]: min_vals[col] = float(c_min)
                        if not np.isnan(c_max) and c_max > max_vals[col]: max_vals[col] = float(c_max)
                
                label_col_candidate = next((c for c in all_columns if c.lower() == 'label'), None)
                if label_col_candidate:
                    val_counts = chunk[label_col_candidate].value_counts().to_dict()
                    for k, v in val_counts.items():
                        label_counts[k] = label_counts.get(k, 0) + int(v)
        except Exception as e:
            print(f"Error processing {file}: {e}")
            
        file_stats.append({
            "file_name": os.path.basename(file),
            "size_bytes": size,
            "rows": file_rows
        })
        total_rows += file_rows

    constant_columns = [col for col in min_vals if min_vals[col] == max_vals[col]]
    
    numerical_cols = [col for col, dt in dtypes.items() if 'int' in dt or 'float' in dt]
    non_numerical_cols = [col for col, dt in dtypes.items() if col not in numerical_cols]
    
    benign_count = sum(v for k, v in label_counts.items() if 'benign' in str(k).lower())
    attack_count = total_rows - benign_count if label_counts else 0
    attack_categories = list(label_counts.keys())
    
    results = {
        "dataset_files": len(csv_files),
        "total_size_bytes": total_size,
        "total_rows": total_rows,
        "total_columns": len(all_columns),
        "columns": all_columns,
        "dtypes": dtypes,
        "numerical_columns": numerical_cols,
        "non_numerical_columns": non_numerical_cols,
        "candidate_label_column": "label" if "label" in [c.lower() for c in all_columns] else None,
        "candidate_attack_column": "label" if "label" in [c.lower() for c in all_columns] else None,
        "benign_samples": benign_count,
        "attack_samples": attack_count,
        "attack_categories": attack_categories,
        "missing_values": missing_counts,
        "infinite_values": inf_counts,
        "constant_columns": constant_columns,
        "file_stats": file_stats
    }
    
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=4)
        
    pd.DataFrame(file_stats).to_csv(out_csv, index=False)
    
    with open(out_md, "w") as f:
        f.write("# CICIoT2023 Dataset Analysis\n\n")
        f.write(f"## 1. Dataset Files\n- Total CSV files: {len(csv_files)}\n\n")
        f.write(f"## 2. Dataset Size\n- Total Size: {total_size / (1024**3):.2f} GB\n- Total Rows: {total_rows}\n\n")
        f.write(f"## 3. Columns\n- Total Columns: {len(all_columns)}\n- Columns list: {', '.join(all_columns)}\n\n")
        f.write(f"## 4. Data Types\n- Numerical: {len(numerical_cols)}\n- Non-numerical: {len(non_numerical_cols)}\n\n")
        f.write(f"## 5. Label Information\n- Candidate label column: {results['candidate_label_column']}\n\n")
        f.write(f"## 6. Attack Categories\n- {', '.join([str(x) for x in attack_categories])}\n\n")
        f.write(f"## 7. Class Distribution\n- Benign: {benign_count}\n- Attack: {attack_count}\n\n")
        
        missing_total = sum(missing_counts.values())
        f.write(f"## 8. Missing Values\n- Total Missing: {missing_total}\n\n")
        
        inf_total = sum(inf_counts.values())
        f.write(f"## 9. Infinite Values\n- Total Infinite: {inf_total}\n\n")
        
        f.write(f"## 10. Duplicate Records\n- Note: Not calculated exactly due to memory constraints across 63 files.\n\n")
        f.write(f"## 11. Constant Features\n- {', '.join(constant_columns) if constant_columns else 'None'}\n\n")
        
        f.write(f"## 12. Potential Identifier/Leakage Columns\n- Need further manual inspection (e.g., timestamps, IP addresses).\n\n")
        f.write("## 13. Initial Observations\n- The dataset requires a standard train/test split.\n")

if __name__ == "__main__":
    run_analysis(
        data_dir=r"data/raw",
        out_json=r"results/dataset_analysis.json",
        out_csv=r"results/dataset_analysis.csv",
        out_md=r"docs/dataset_analysis.md"
    )
