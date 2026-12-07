import numpy as np
import pandas as pd

def create_splits(df: pd.DataFrame, train_ratio: float, update_ratio: float, test_ratio: float, seed: int):
    """
    Randomly partitions a DataFrame into train, update, and test splits.
    Uses a seeded random generator for reproducibility.
    """
    assert np.isclose(train_ratio + update_ratio + test_ratio, 1.0)
    
    # We create a random state based on a hash of a unique combination or just standard sequence if we want to stream.
    # Since we stream chunk by chunk, using a global random state across chunks is fine, 
    # but to be perfectly reproducible regardless of chunk size, we should hash the row index or features.
    # For speed, we will just use pandas' sample with a fixed seed per chunk + offset.
    
    # Generate random numbers for each row
    rng = np.random.RandomState(seed)
    rand_vals = rng.rand(len(df))
    
    train_mask = rand_vals < train_ratio
    update_mask = (rand_vals >= train_ratio) & (rand_vals < (train_ratio + update_ratio))
    test_mask = rand_vals >= (train_ratio + update_ratio)
    
    return df[train_mask], df[update_mask], df[test_mask]
