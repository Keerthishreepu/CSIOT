import pandas as pd
import numpy as np
import joblib
import os
import yaml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class CandidateTrainer:
    def __init__(self, config_path="configs/m6_adaptation.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

    def split_data(self, df):
        val_size = self.config['adaptation']['validation_size']
        random_state = self.config['adaptation']['random_state']
        
        y = df['binary_label']
        X = df.drop(columns=['binary_label'])
        if 'Number' in X.columns:
            X = X.drop(columns=['Number'])
            
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_size, stratify=y, random_state=random_state
        )
        return X_train, X_val, y_train, y_val

    def preprocess_data(self, X_train, X_val, imputer_path):
        imputer = joblib.load(imputer_path)
        # Apply transform ONLY, NEVER fit on update/validation
        features = X_train.columns
        X_train_proc = pd.DataFrame(imputer.transform(X_train), columns=features, index=X_train.index)
        X_val_proc = pd.DataFrame(imputer.transform(X_val), columns=features, index=X_val.index)
        return X_train_proc, X_val_proc

    def train_and_evaluate(self, X_train, y_train, X_val, y_val):
        random_state = self.config['adaptation']['random_state']
        
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=50, random_state=random_state, n_jobs=-1),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
            'Linear SVM': LinearSVC(max_iter=2000, random_state=random_state, dual=False)
        }
        
        metrics = []
        trained_models = {}
        
        for name, model in models.items():
            X_t_arr = X_train.values if hasattr(X_train, 'values') else X_train
            X_v_arr = X_val.values if hasattr(X_val, 'values') else X_val
            
            model.fit(X_t_arr, y_train)
            trained_models[name] = model
            
            y_pred = model.predict(X_v_arr)
            
            acc = accuracy_score(y_val, y_pred)
            prec = precision_score(y_val, y_pred, zero_division=0)
            rec = recall_score(y_val, y_pred, zero_division=0)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            
            metrics.append({
                'model': name,
                'candidate_accuracy': float(acc),
                'candidate_precision': float(prec),
                'candidate_recall': float(rec),
                'candidate_f1': float(f1)
            })
            
        return metrics, trained_models

    def save_candidates(self, trained_models, base_dir="models/adaptive_candidates"):
        os.makedirs(base_dir, exist_ok=True)
        paths = {}
        
        mapping = {
            'Random Forest': ('rf', 'random_forest_candidate.joblib'),
            'Logistic Regression': ('lr', 'logistic_regression_candidate.joblib'),
            'Linear SVM': ('svm', 'svm_candidate.joblib')
        }
        
        for name, model in trained_models.items():
            folder, filename = mapping[name]
            dir_path = os.path.join(base_dir, folder)
            os.makedirs(dir_path, exist_ok=True)
            
            model_path = os.path.join(dir_path, filename)
            joblib.dump(model, model_path)
            paths[name] = model_path
            
        return paths
