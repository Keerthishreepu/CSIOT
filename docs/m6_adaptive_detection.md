# M6: Adaptive Detection, Drift Monitoring and Controlled Retraining

## 1. M6 Objective
The objective of M6 is to enable the intrusion detection system to be truly adaptive. It continuously monitors the data streams for drift and tracks model performance, triggering controlled retraining of candidate models when necessary, without automatically modifying deployed models.

## 2. Why Adaptation Is Needed
As network environments evolve, new attacks or benign usage patterns emerge. This causes "concept drift" or "data drift", degrading the performance of static models over time. Adaptation ensures the system remains robust.

## 3. Data Used
- `data/processed/update/update.parquet`: Used for drift detection against the reference baseline and for controlled retraining/validation of candidate models.
- `data/processed/train/train.parquet`: Used purely to establish the reference distribution baseline for drift monitoring.

## 4. Data Not Used
**The final M2 test partition (`data/processed/test/test.parquet`) was intentionally excluded from M6 and remains reserved for final evaluation.**

## 5. Drift Detection
We implement complementary drift metrics on the 38 designated numerical features.

## 6. PSI
Population Stability Index (PSI) measures the shift in the distribution of numerical features. A higher PSI indicates significant shifts between the reference (training) and update data.

## 7. KS Test
Kolmogorov-Smirnov (KS) test is used to measure the statistical difference between feature distributions.

## 8. Performance Monitoring
We continuously evaluate the F1 score, Accuracy, Precision, and Recall of the currently deployed models on incoming labeled `update` data and compare them to the M3 development baselines.

## 9. Adaptation Trigger
Adaptation is triggered if we observe significant performance degradation (e.g., F1 drop >= 0.02) or substantial feature drift across the update stream. 

## 10. Candidate Retraining
Upon a trigger, Random Forest, Logistic Regression, and Linear SVM models are retrained using the `update` data. The data is stratified and split, applying the frozen M3 median imputer.

## 11. Candidate Validation
The retrained models are evaluated on a held-out validation portion of the `update` data (e.g., 20%).

## 12. Candidate Selection
A candidate is selected if its F1 score improves beyond a set threshold without materially dropping the recall compared to the currently deployed model's performance on the update set.

## 13. Deployment Safety
No model is deployed automatically in M6. The `deployment.enabled` configuration remains explicitly `false`. Candidates are saved in an isolated `adaptive_candidates` directory.

## 14. Reproducibility
All data splits and algorithms enforce `random_state=42` to ensure the candidate models can be reliably reproduced. 

## 15. Limitations
M6 demonstrates controlled adaptation rather than claiming that drift detection alone proves improved real-world generalization. Statistical drift may not always perfectly align with classification degradation.

## 16. M7 Next Step
M7 will evaluate the isolated candidate models against the pristine final TEST dataset, handle model registry, and execute controlled deployment or rollbacks.
