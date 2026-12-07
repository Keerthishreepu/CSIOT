import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import warnings
import json
import os
import matplotlib.pyplot as plt
import yaml

class DriftDetector:
    def __init__(self, config_path="configs/m6_adaptation.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
    def check_test_file_exclusion(self, path):
        if 'test.parquet' in path:
            raise ValueError("Test dataset MUST NEVER be used for drift detection.")

    def calculate_psi(self, expected, actual, buckets=10):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # Use quantiles to define bins
            breakpoints = np.arange(0, buckets + 1) / (buckets) * 100
            breakpoints = np.percentile(expected, breakpoints)
            breakpoints = np.unique(breakpoints)
            
            if len(breakpoints) < 2:
                # Add minimal noise to create bins or return 0 if identical
                if len(np.unique(expected)) == 1 and len(np.unique(actual)) == 1 and expected[0] == actual[0]:
                    return 0.0
                return 0.0 
            
            # Add epsilon to boundaries to catch all values
            breakpoints[0] -= 1e-5
            breakpoints[-1] += 1e-5

            expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
            actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)
            
            def sub_psi(e_perc, a_perc):
                if a_perc == 0:
                    a_perc = 0.0001
                if e_perc == 0:
                    e_perc = 0.0001
                value = (e_perc - a_perc) * np.log(e_perc / a_perc)
                return value
                
            psi_value = np.sum(sub_psi(expected_percents[i], actual_percents[i]) for i in range(0, len(expected_percents)))
            
            return psi_value

    def get_reference_data(self, train_path):
        self.check_test_file_exclusion(train_path)
        sample_size = self.config['reference']['sample_size']
        random_state = self.config['reference']['random_state']
        
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(train_path)
        df_list = []
        total_rows = 0
        for i in range(pf.num_row_groups):
            df_list.append(pf.read_row_group(i).to_pandas())
            total_rows += len(df_list[-1])
            if total_rows >= sample_size * 2: # Get a bit more for sampling
                break
                
        df = pd.concat(df_list, ignore_index=True)
        if len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=random_state)
        return df

    def detect_drift(self, reference_df, update_df, numerical_features):
        drift_metrics = []
        drift_features = 0
        
        psi_high = self.config['drift']['psi_high_threshold']
        ks_alpha = self.config['drift']['ks_alpha']
        
        for feature in numerical_features:
            ref_vals = reference_df[feature].values
            upd_vals = update_df[feature].values
            
            psi = self.calculate_psi(ref_vals, upd_vals)
            ks_stat, ks_pvalue = ks_2samp(ref_vals, upd_vals)
            
            # Using PSI for drift flag as KS is too sensitive to large sample sizes
            has_drift = bool(psi >= psi_high)
            
            if has_drift:
                drift_features += 1
                
            drift_metrics.append({
                'feature': feature,
                'psi': float(psi) if not np.isnan(psi) and not np.isinf(psi) else 0.0,
                'ks_statistic': float(ks_stat),
                'ks_pvalue': float(ks_pvalue),
                'drift_flag': has_drift
            })
            
        # calculate summaries
        num_features = len(numerical_features)
        summary = {
            'number_of_features_with_drift': drift_features,
            'percentage_of_features_with_drift': drift_features / num_features if num_features > 0 else 0,
            'mean_psi': float(np.mean([m['psi'] for m in drift_metrics])),
            'median_psi': float(np.median([m['psi'] for m in drift_metrics])),
            'max_psi': float(np.max([m['psi'] for m in drift_metrics])),
            'mean_ks_statistic': float(np.mean([m['ks_statistic'] for m in drift_metrics]))
        }
            
        return drift_metrics, summary
        
    def plot_psi(self, drift_metrics, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        features = [m['feature'] for m in drift_metrics]
        psis = [m['psi'] for m in drift_metrics]
        
        # Sort by PSI
        sorted_indices = np.argsort(psis)[::-1][:20] # Top 20
        top_features = [features[i] for i in sorted_indices]
        top_psis = [psis[i] for i in sorted_indices]
        
        plt.figure(figsize=(10, 6))
        plt.barh(top_features[::-1], top_psis[::-1], color='skyblue')
        plt.axvline(x=self.config['drift']['psi_high_threshold'], color='red', linestyle='--', label='High Drift Threshold')
        plt.xlabel('Population Stability Index (PSI)')
        plt.title('Feature PSI Distribution (Top 20)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
