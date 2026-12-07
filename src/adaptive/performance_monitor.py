import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import yaml
import os

class PerformanceMonitor:
    def __init__(self, config_path="configs/m6_adaptation.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

    def evaluate_models(self, X, y, model_paths):
        results = []
        for model_name, path in model_paths.items():
            if not os.path.exists(path):
                print(f"Warning: Model path {path} not found.")
                continue
            model = joblib.load(path)
            # Use .values if X is a DataFrame to avoid warnings
            X_arr = X.values if hasattr(X, 'values') else X
            y_pred = model.predict(X_arr)
            
            acc = accuracy_score(y, y_pred)
            prec = precision_score(y, y_pred, zero_division=0)
            rec = recall_score(y, y_pred, zero_division=0)
            f1 = f1_score(y, y_pred, zero_division=0)
            
            tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
            
            results.append({
                'model': model_name,
                'accuracy': float(acc),
                'precision': float(prec),
                'recall': float(rec),
                'f1': float(f1),
                'true_positive': int(tp),
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn)
            })
        return results

    def compare_with_baseline(self, current_results, baseline_csv_path):
        baseline_df = pd.read_csv(baseline_csv_path)
        comparison = []
        
        for curr in current_results:
            model_name = curr['model']
            
            base_row = baseline_df[baseline_df['Model'] == model_name]
            if base_row.empty:
                continue
                
            base_f1 = base_row['F1'].values[0]
            base_prec = base_row['Precision'].values[0]
            base_rec = base_row['Recall'].values[0]
            
            comparison.append({
                'model': model_name,
                'baseline_f1': float(base_f1),
                'update_f1': float(curr['f1']),
                'f1_change': float(curr['f1'] - base_f1),
                'baseline_precision': float(base_prec),
                'update_precision': float(curr['precision']),
                'precision_change': float(curr['precision'] - base_prec),
                'baseline_recall': float(base_rec),
                'update_recall': float(curr['recall']),
                'recall_change': float(curr['recall'] - base_rec)
            })
            
        return comparison
