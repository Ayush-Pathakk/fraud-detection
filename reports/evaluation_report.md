# Evaluation report


Model version: `1.0.0` | deployed model: **random_forest** (isotonic calibration) | seed 42 | data: real

## 1. Data

| rows_raw | rows_dropped_invalid_label | rows_dropped_duplicates | rows_clean | missing_feature_values | n | n_fraud | fraud_rate | imbalance_ratio |
|---|---|---|---|---|---|---|---|---|
| 284807 | 0 | 1081 | 283726 | 0 | 283726 | 473 | 0.00167 | 598.84355 |


Splits (stratified 60/20/20): train=170235 rows / 284 fraud, val=56745 rows / 94 fraud, test=56746 rows / 95 fraud

## 2. Model comparison

Thresholds for precision/recall/F1 are the F1-optimal thresholds chosen on **validation**; the same threshold is then applied to test. The model was selected on validation PR-AUC before test results were inspected.

| model | variant | split | pr_auc | roc_auc | brier | recall_at_1%_fpr | threshold | precision | recall | f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | baseline | val | 0.0017 | 0.5000 | 0.0017 | 0.0000 | 0.0017 | 0.0017 | 1.0000 | 0.0033 |
| baseline | baseline | test | 0.0017 | 0.5000 | 0.0017 | 0.0000 | 0.0017 | 0.0017 | 1.0000 | 0.0033 |
| logistic_regression | uncalibrated | val | 0.7895 | 0.9819 | 0.0234 | 0.8936 | 1.0000 | 0.8764 | 0.8298 | 0.8525 |
| logistic_regression | uncalibrated | test | 0.6805 | 0.9627 | 0.0242 | 0.8421 | 1.0000 | 0.8276 | 0.7579 | 0.7912 |
| random_forest | uncalibrated | val | 0.8695 | 0.9544 | 0.0004 | 0.9043 | 0.5244 | 0.9186 | 0.8404 | 0.8778 |
| random_forest | uncalibrated | test | 0.8163 | 0.9366 | 0.0005 | 0.8526 | 0.5244 | 0.9571 | 0.7053 | 0.8121 |
| logistic_regression | calibrated (isotonic) | val | 0.7976 | 0.9797 | 0.0005 | 0.9043 | 0.6794 | 0.8837 | 0.8085 | 0.8444 |
| logistic_regression | calibrated (isotonic) | test | 0.7045 | 0.9609 | 0.0006 | 0.8421 | 0.6794 | 0.8831 | 0.7158 | 0.7907 |
| random_forest | calibrated (isotonic) | val | 0.8701 | 0.9619 | 0.0004 | 0.9043 | 0.4433 | 0.8901 | 0.8617 | 0.8757 |
| random_forest | calibrated (isotonic) | test | 0.8101 | 0.9554 | 0.0005 | 0.8526 | 0.4433 | 0.9342 | 0.7474 | 0.8304 |


Confusion-matrix counts (tn/fp/fn/tp) are in `model_comparison.csv`.

## 3. Calibration (validation)

Calibration is cross-fitted on the training set only (no validation/test leakage); method chosen per model by validation Brier score.

| model | variant | brier | mean_predicted_prob | observed_fraud_rate |
|---|---|---|---|---|
| logistic_regression | calibrated (isotonic) | 0.0005 | 0.0017 | 0.0017 |
| logistic_regression | calibrated (sigmoid) | 0.0006 | 0.0018 | 0.0017 |
| logistic_regression | uncalibrated | 0.0234 | 0.0713 | 0.0017 |
| random_forest | calibrated (isotonic) | 0.0004 | 0.0017 | 0.0017 |
| random_forest | calibrated (sigmoid) | 0.0004 | 0.0018 | 0.0017 |
| random_forest | uncalibrated | 0.0004 | 0.0020 | 0.0017 |


## 4. Cost-sensitive decisioning

Illustrative cost assumptions (NOT real financial figures): `{'missed_fraud_cost': 500.0, 'false_block_cost': 30.0, 'review_cost': 5.0, 'review_catch_rate': 0.95}`. Thresholds are optimised on validation using calibrated probabilities; test rows use those frozen thresholds.

Optimised policy: review >= 0.0419, block >= 0.3950; binary optimum threshold = 0.0778.

| split | policy | n_approve | n_review | n_block | fraud_approved(missed) | legit_blocked(false_block) | total_cost | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| val | Approve everything | 56745 | 0 | 0 | 94 | 0 | 47000.00 | 828.27 |
| val | Default 0.5, binary, uncalibrated scores | 56658 | 0 | 87 | 15 | 8 | 7740.00 | 136.40 |
| val | Default 0.5, binary, calibrated probs | 56656 | 0 | 89 | 15 | 10 | 7800.00 | 137.46 |
| val | Optimised binary threshold, calibrated | 56645 | 0 | 100 | 11 | 17 | 6010.00 | 105.91 |
| val | Optimised APPROVE/REVIEW/BLOCK, calibrated | 56624 | 30 | 91 | 10 | 10 | 5525.00 | 97.37 |
| test | Approve everything | 56746 | 0 | 0 | 95 | 0 | 47500.00 | 837.06 |
| test | Default 0.5, binary, uncalibrated scores | 56673 | 0 | 73 | 27 | 5 | 13650.00 | 240.55 |
| test | Default 0.5, binary, calibrated probs | 56672 | 0 | 74 | 26 | 5 | 13150.00 | 231.73 |
| test | Optimised binary threshold, calibrated | 56656 | 0 | 90 | 19 | 14 | 9920.00 | 174.81 |
| test | Optimised APPROVE/REVIEW/BLOCK, calibrated | 56640 | 30 | 76 | 18 | 5 | 9450.00 | 166.53 |


Decision outcomes on test with the optimised 3-way policy:

| decision | fraud | legit |
|---|---|---|
| APPROVE | 18 | 56622 |
| REVIEW | 6 | 24 |
| BLOCK | 71 | 5 |


## 5. SHAP - top features (mean |SHAP|, validation sample)

| feature | mean_abs_shap |
|---|---|
| V14 | 0.08485 |
| V12 | 0.07066 |
| V4 | 0.05471 |
| V11 | 0.04813 |
| V10 | 0.04655 |
| V3 | 0.04170 |
| V17 | 0.03198 |
| V16 | 0.01914 |
| V7 | 0.01527 |
| V9 | 0.01137 |


Plots: `shap_global_importance.png`, `shap_beeswarm.png`, `shap_local_*.png`. Features V1-V28 are anonymised PCA components.

## 6. Assumptions and limitations

- Cost figures are illustrative assumptions, not real financial data; no real savings are claimed.
- Thresholds are tuned on one validation split; with few frauds the optimum is noisy (a different seed/split will shift it).
- V1-V28 are PCA components computed by the dataset publisher on all rows before splitting (mild unsupervised leakage outside our control); `Time` is used only as hour-of-day.
- Duplicates were removed before splitting so identical rows cannot cross splits.
- SHAP explains the base (uncalibrated) model's output; features are anonymised so explanations are not business-readable beyond direction/size.
- Static, offline data: no concept drift, adversarial adaptation or latency evaluation.
