# Experiment Log

All metrics come from code output. Cross-validation (CV) is 5-fold stratified CV on the training set (5,090,096 rows, 6,570 fraud), random seed 42. The test set (1,272,524 rows, 1,643 fraud) is used only for the trivial baselines below.

## Experiment 1: Trivial baselines (test set)

| Model | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Always legitimate | 0 | 0 | 0 | 0.99871 | 0.5 | 0.001291 |
| Always fraud | 0.001291 | 1 | 0.002579 | 0.001291 | 0.5 | 0.001291 |

PR-AUC of a model without skill equals the fraud rate (0.001291).

## Experiment 2: Logistic Regression on feature sets A, B, and C

Configuration: LogisticRegression(class_weight="balanced", max_iter=1000); one-hot encoding for type; log1p and standardization for amount and balances; standardization for step. Precision and recall use the threshold 0.5. Runtime: about 35 seconds per 5-fold CV run. Results are also saved in reports/logreg_feature_set_comparison.csv.

| Feature set | PR-AUC mean | PR-AUC std | ROC-AUC mean | Recall mean | Precision mean |
|---|---|---|---|---|---|
| A (step, amount, type) | 0.0334 | 0.0049 | 0.904 | 0.882 | 0.0044 |
| B (A + old balances) | 0.0575 | 0.0040 | 0.979 | 0.983 | 0.0131 |
| C (A + all four balances) | 0.6050 | 0.0123 | 0.995 | 0.989 | 0.0271 |

Observations (measured):
- All three sets are far above the chance level (PR-AUC 0.0013).
- PR-AUC rises from 0.033 (A) to 0.057 (B) to 0.605 (C).
- PR-AUC varies from fold to fold with a standard deviation of about 0.004 to 0.012.

Interpretation (not proven):
- The large jump from B to C is consistent with leakage through the two balances recorded after the transaction (Decision 6). It was not measured which of the two columns causes it.
- A linear model may use the relation between amount and old balance poorly; tree-based models will show whether this is the case.

Limitations: CV folds are not independent, so fold-to-fold statistics are only a rough guide for significance. Precision, recall, and F1 depend on the threshold 0.5 and the class weights; the threshold has not been tuned yet.