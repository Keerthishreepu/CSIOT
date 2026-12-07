# M2 Preprocessing Report

## 1. Dataset
CICIoT2023 dataset consisting of 63 CSV files (~9.3 GB, ~45 million rows).

## 2. Label Mapping
- Original column `Label` containing "BENIGN" and 33 attack categories.
- New target column: `binary_label`.
- Mapping logic: 
  - `BENIGN` -> `0`
  - All other categories -> `1`
- Original `Label` column is preserved for subsequent multi-class analysis or category-specific performance evaluation.

## 3. Feature Review
See `docs/feature_review.md` for a detailed breakdown.
- 40 original features.
- 1 feature excluded (`Number` - sequential index artifact).
- 38 numerical features selected as inputs.
- 2 label columns (`Label`, `binary_label`).

## 4. Missing Value Strategy
- Overall missing values are extremely sparse (e.g., < 1000 rows across 45 million).
- **Strategy:** Median imputation.
- **Implementation:** Due to the large dataset size, a 500,000-row sample was randomly drawn strictly from the training split during an initial pass to calculate a highly stable median for each numerical feature. This median dictionary was then used to fill missing values globally during the processing pass.

## 5. Infinite Value Strategy
- Infinite values (`inf`, `-inf`) present primarily in the `Rate` column.
- **Strategy:** Replaced with `NaN` before imputation, resulting in infinite values being replaced by the training median.

## 6. Duplicate Analysis
- Given the dataset size (9.3 GB), an exact in-memory duplicate drop across all 63 files was skipped to prevent Out-Of-Memory (OOM) failures.
- Furthermore, identical network flow summaries (packet sizes, identical flags) are legitimately frequent during DoS/DDoS floods, so dropping them aggressively could artificially distort the class distributions.
- **Decision:** Exact duplicate removal was not performed in this pipeline.

## 7. Potential Leakage Analysis
- Target columns (`Label`, `binary_label`) are strictly isolated from the feature input set during preprocessing.
- `Time_To_Live` is kept but marked for potential sensitivity analysis.
- The `Number` column was explicitly dropped to prevent index-based leakage.

## 8. Selected Features
`Header_Length`, `Protocol Type`, `Time_To_Live`, `Rate`, `fin_flag_number`, `syn_flag_number`, `rst_flag_number`, `psh_flag_number`, `ack_flag_number`, `ece_flag_number`, `cwr_flag_number`, `ack_count`, `syn_count`, `fin_count`, `rst_count`, `HTTP`, `HTTPS`, `DNS`, `Telnet`, `SMTP`, `SSH`, `IRC`, `TCP`, `UDP`, `DHCP`, `ARP`, `ICMP`, `IGMP`, `IPv`, `LLC`, `Tot sum`, `Min`, `Max`, `AVG`, `Std`, `Tot size`, `IAT`, `Variance`.

## 9. Excluded Features
- `Number`: Identified as a dataset-specific sequence artifact.

## 10. Train/Update/Test Method
- **Method:** Chunk-based sequential random assignment using Welford's partitioning concept via seeded RNG array masks per chunk.
- **Ratios:** 
  - Train: 60%
  - Update: 20%
  - Test: 20%
- **Storage:** Exported to highly efficient Parquet files (`train.parquet`, `update.parquet`, `test.parquet`).

## 11. Class Distribution
The dataset is heavily imbalanced (approx. 2.3% benign, 97.7% attack). This natural distribution was preserved proportionally via the random splitting logic across the splits. Detailed counts are saved in `results/split_statistics.json`. No artificial balancing (SMOTE) was applied at this stage.

## 12. Data Leakage Prevention
- **Imputation:** Statistics calculated exclusively on a sample of the **training** set. The test and update streams were entirely blind during this step.
- **Features:** Target columns are explicitly detached from the feature matrix metadata.
- **Testing:** The final test set is sequestered into an isolated `test.parquet` file, to be strictly loaded only during final evaluation.

## 13. Reproducibility
- Base seed `42` utilized for the configuration.
- The chunk-wise random splitting assigns `seed + chunk_idx` to guarantee exact deterministic row partitioning even across multiple executions.

## 14. Limitations
- Duplicate detection is approximate / deferred due to hardware bounds and theoretical validity of repeating DoS flows.
- Imputation median is computed over a large, representative sample (500k rows) rather than an exact full-pass median across all 27M train rows due to streaming limitations.
