# Phase 9 Final Experimental Evaluation

## 1. Objective
Perform the final scientific experimental evaluation of the implemented IDS system using the untouched final test dataset.

## 2. Dataset
- Dataset Name: CICIoT2023 (Final Test Split)
- Source: Processed and saved in phase 2
- Test Rows: 8999517
- Features: 38
- Benign Count: 209686
- Attack Count: 8789831

## 3. Evaluation Protocol
The evaluation was conducted on an untouched final test set (`data/processed/test/test.parquet`). The existing models were loaded without retraining or test-driven tuning. A chunk-based (row-group) processing strategy was utilized to ensure memory safety. Collaboration parameters (`alpha=0.6`, `beta=0.9`) were fixed.

## 4. Individual Agent Results

### RF
- Accuracy: 0.9855
- Precision: 1.0000
- Recall: 0.9852
- F1: 0.9925
- Specificity: 0.9993
- FPR: 0.0007
- FNR: 0.0148
- ROC-AUC: 0.9976674980128103
- PR-AUC: 0.9999223308691051

### LR
- Accuracy: 0.9770
- Precision: 1.0000
- Recall: 0.9765
- F1: 0.9881
- Specificity: 0.9996
- FPR: 0.0004
- FNR: 0.0235
- ROC-AUC: 0.9947863877715479
- PR-AUC: 0.9998763706957722

### SVM
- Accuracy: 0.9766
- Precision: 1.0000
- Recall: 0.9761
- F1: 0.9879
- Specificity: 0.9999
- FPR: 0.0001
- FNR: 0.0239
- ROC-AUC: 0.9947863877715479
- PR-AUC: 0.9998642627861223

## 5. Collaborative IDS Results
- Accuracy: 0.9770
- Precision: 1.0000
- Recall: 0.9765
- F1: 0.9881
- Specificity: 0.9999
- FPR: 0.0001
- FNR: 0.0235

## 6. Per-Attack-Category Binary Detection
Three test samples had binary attack labels but no populated categorical attack label. They were included in the binary evaluation and excluded from per-attack-category analysis.

See `per_attack_metrics.csv` and `figures/per_attack_detection_rate.png` for detailed binary detection rates by category. This represents binary detection capability (attack vs benign), not multi-class classification.

## 7. Computational Performance
- Total evaluation time: 130.22s
- Throughput: 69112.61 samples/s
- Peak memory: 502.34 MB
- Average time per sample: 0.000014s

## 8. Cloud/Adaptive/Lifecycle Integration Status
- Edge: operational
- Collaboration: operational
- Cloud telemetry: operational
- Adaptive monitoring: operational
- Lifecycle management: operational
- Rollback: available
(Validated during M8 integration test)

## 9. Leakage and Reproducibility Audit
- Test set used for training/tuning: NO
- Models retrained: NO
- Thresholds/Alpha/Beta changed: NO
- Test file modified: NO
- Random seed: 42

## 10. Limitations
- Inference latency measured on a development environment, not constrained IoT edge hardware.
- Exact full-test ROC/PR computed by aggregating scores in memory at the final step, which required peak memory suitable for this specific system but may be constrained on edge devices.

## 11. Key Experimental Observations
- The collaborative decision engine successfully integrated predictions from all three base models across 8999517 unseen test samples.
