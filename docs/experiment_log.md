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


## Experiment 3: Logistic Regression vs HistGradientBoosting on feature sets A, B, and C

Configuration: HistGradientBoostingClassifier(class_weight="balanced", random_state=42) with scikit-learn defaults otherwise; numeric columns unscaled; type one-hot encoded. Same 5 folds as Experiment 2. Per-fold results are in reports/cv_folds_<model>_<set>.csv and the summary is in reports/model_comparison.csv. Runtime per 5-fold run: about 25 to 35 seconds (Logistic Regression) and about 77 to 80 seconds (HistGradientBoosting).

| Model | Feature set | PR-AUC mean | PR-AUC std | ROC-AUC mean | Recall mean | Precision mean |
|---|---|---|---|---|---|---|
| Logistic Regression | A | 0.0334 | 0.0049 | 0.904 | 0.882 | 0.0044 |
| Logistic Regression | B | 0.0575 | 0.0040 | 0.979 | 0.983 | 0.0131 |
| Logistic Regression | C | 0.6050 | 0.0123 | 0.995 | 0.989 | 0.0271 |
| HistGradientBoosting | A | 0.3658 | 0.0167 | 0.968 | 0.889 | 0.0127 |
| HistGradientBoosting | B | 0.8660 | 0.0358 | 0.999 | 0.993 | 0.0887 |
| HistGradientBoosting | C | 0.9483 | 0.0188 | 0.999 | 0.995 | 0.2301 |

Observations (measured):
- The Logistic Regression results of Experiment 2 were reproduced exactly with the same seed.
- HistGradientBoosting has a higher PR-AUC than Logistic Regression on all three feature sets (A: 0.366 vs 0.033, B: 0.866 vs 0.057, C: 0.948 vs 0.605).
- Adding the old balances (A to B) raises PR-AUC by 0.050 for Logistic Regression and by 0.500 for HistGradientBoosting. Adding the new balances (B to C) raises it by 0.548 and by 0.082.
- Precision at the threshold 0.5 is low (0.004 to 0.230) while recall is high (0.88 to 0.995). The threshold has not been tuned.

Interpretation (not proven):
- The large gain of HistGradientBoosting on B may come from its ability to use the relation between amount and old balance (amount equals the old balance in 97.8% of fraud). This was not tested in isolation.
- The new balance columns add comparatively little for HistGradientBoosting beyond the old balances. Fold-level significance was not tested.
- The strong signal in B may reflect how the simulator generates fraud and may not transfer to real data.
- The gain of HistGradientBoosting on A may come from step or amount; an ablation without step is planned.


## Experiment 4: Ablation of step (HistGradientBoosting, feature set A)

Configuration: same model and folds as Experiment 3, but the input columns are only amount and type. Per-fold results are in reports/cv_folds_hist_gradient_boosting_A_without_step.csv. Runtime: 62 seconds.

| Input columns | PR-AUC mean | PR-AUC std | ROC-AUC mean | Recall mean | Precision mean |
|---|---|---|---|---|---|
| step, amount, type | 0.3658 | 0.0167 | 0.968 | 0.889 | 0.0127 |
| amount, type | 0.2029 | 0.0050 | 0.919 | 0.802 | 0.0070 |

Observations (measured):
- Removing step lowers PR-AUC by 0.163 (about 45% of the value with step).
- Without step, PR-AUC is still about 157 times the chance level (0.001291).

Interpretation (not proven):
- The effect of step may reflect the time structure of the simulation: the fraud count per period is nearly constant while the transaction volume drops in the late period, so the fraud rate is about ten times higher there (Decision 7). It was not tested which part of step carries the signal.
- Signal from step may not transfer to real data. A time-based split (train on early and middle steps, test on late steps) is planned as a robustness check.