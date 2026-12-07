import glob
import os

def get_csv_files(data_dir: str):
    return sorted(glob.glob(os.path.join(data_dir, "*.csv")))
