import numpy as np
import pandas as pd
import json

class Preprocessor:
    def __init__(self, label_col="Label", binary_col="binary_label"):
        self.label_col = label_col
        self.binary_col = binary_col
        self.impute_stats = {}
        self.selected_features = []
        self.excluded_features = []
        self.is_fitted = False
        
        # We will collect a sample of training data to compute the median
        self._train_sample_buffer = []
        self._max_sample_size = 500000

    def clean_invalid_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace inf and -inf with NaN in numerical columns."""
        # Only apply to numerical columns to save time and avoid pandas warnings
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        return df

    def create_binary_label(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.label_col in df.columns:
            df[self.binary_col] = (df[self.label_col].str.upper() != "BENIGN").astype(int)
        return df

    def partial_fit_imputer(self, df_train: pd.DataFrame, numerical_cols: list):
        """Collect samples from training data to calculate median later."""
        if len(self._train_sample_buffer) < self._max_sample_size:
            # We sample proportionally or just take the first N
            take_n = min(len(df_train), self._max_sample_size - len(self._train_sample_buffer))
            sample_df = df_train[numerical_cols].iloc[:take_n]
            self._train_sample_buffer.append(sample_df)

    def finalize_imputer(self):
        """Calculate the median based on collected training samples."""
        if not self._train_sample_buffer:
            raise ValueError("No training data provided to fit imputer.")
        sampled_train = pd.concat(self._train_sample_buffer, ignore_index=True)
        for col in sampled_train.columns:
            median_val = float(sampled_train[col].median(skipna=True))
            if np.isnan(median_val):
                median_val = 0.0 # Fallback
            self.impute_stats[col] = median_val
        self.is_fitted = True
        self._train_sample_buffer = [] # Free memory

    def transform_impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply imputation using fitted median stats."""
        if not self.is_fitted:
            raise ValueError("Preprocessor imputer is not fitted yet.")
        for col, stat in self.impute_stats.items():
            if col in df.columns:
                df[col] = df[col].fillna(stat)
        return df
    
    def save_metadata(self, filepath: str, split_ratios: dict, seed: int):
        metadata = {
            "selected_features": self.selected_features,
            "excluded_features": self.excluded_features,
            "imputation_strategy": "median (approximated on 500k train sample)",
            "imputation_stats": self.impute_stats,
            "label_column": self.label_col,
            "binary_label_column": self.binary_col,
            "random_seed": seed,
            "split_ratios": split_ratios,
            "preprocessing_version": "1.0"
        }
        with open(filepath, "w") as f:
            json.dump(metadata, f, indent=4)
