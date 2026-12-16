# Experiment Log

All metrics come from code output. Cross-validation (CV) is 5-fold stratified CV on the training set (5,090,096 rows, 6,570 fraud), random seed 42. The test set (1,272,524 rows, 1,643 fraud) is used for the trivial baselines (Experiment 1) and exactly once for the final evaluation (Experiments 18 and 19); no model, feature, or threshold decision used it.

## Experiment 1: Trivial baselines (test set)

| Model | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Always legitimate | 0 | 0 | 0 | 0.99871 | 0.5 | 0.001291 |
| Always fraud | 0.001291 | 1 | 0.002579 | 0.001291 | 0.5 | 0.001291 |

PR-AUC of a model without skill equals the fraud rate (0.001291).
- Note: precision is undefined when no alert is raised (TP + FP = 0). The evaluation code reports it as 0, so the always-normal baseline shows precision 0 in the result tables; the report writes it as undefined.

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
- Adding the old balances (A to B) raises PR-AUC by 0.024 for Logistic Regression and by 0.500 for HistGradientBoosting. Adding the new balances (B to C) raises it by 0.548 and by 0.082.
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


## Experiment 5: Random Forest and three-model comparison

Configuration: RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42) with scikit-learn defaults otherwise (fully grown trees); numeric columns unscaled; type one-hot encoded. Same 5 folds as Experiments 2 and 3. Per-fold results are in reports/cv_folds_random_forest_<set>.csv and the summary is in reports/model_comparison_random_forest.csv. Runtime per 5-fold run: 457 s (A), 420 s (B), 413 s (C). Peak memory use was about 89% of the 16 GB RAM (read from Windows Task Manager, usually about 85%).

| Feature set | PR-AUC mean | PR-AUC std | ROC-AUC mean | Recall mean | Precision mean |
|---|---|---|---|---|---|
| A | 0.3904 | 0.0074 | 0.851 | 0.398 | 0.449 |
| B | 0.8724 | 0.0087 | 0.989 | 0.780 | 0.872 |
| C | 0.9409 | 0.0058 | 0.997 | 0.832 | 0.935 |

PR-AUC difference per fold, Random Forest minus HistGradientBoosting (same folds):
- A: +0.0289, +0.0409, +0.0341, -0.0004, +0.0191 (mean +0.025)
- B: -0.0050, +0.0558, -0.0064, -0.0074, -0.0050 (mean +0.006)
- C: -0.0106, +0.0170, -0.0094, -0.0162, -0.0174 (mean -0.007)

Observations (measured):
- Random Forest has a higher mean PR-AUC on A, about equal on B, and a lower one on C. No model is best on all feature sets at default settings.
- The positive mean difference on B comes from one fold (+0.056); the other four folds are slightly negative.
- Random Forest has a lower ROC-AUC than HistGradientBoosting on all three feature sets.
- Random Forest has a smaller PR-AUC standard deviation on all three feature sets and takes about five times longer per run.
- Precision and recall at the threshold 0.5 differ strongly between models and are not comparable across models.

Interpretation (not proven):
- Fully grown trees give many rows the same score, which could explain the lower ROC-AUC. This was not tested.
- The cause of the large PR-AUC spread of HistGradientBoosting on B was not investigated.

Limitations: five paired differences are too few for a reliable significance statement. A hypothesis test is planned after hyperparameter tuning.


## Experiment 6: Random search for Logistic Regression (feature set A)

Configuration: 15 random candidates from the Logistic Regression search space of Decision 11 (C log-uniform in [1e-3, 1e2], class_weight in {"balanced", None}), scored by PR-AUC on the same 5 folds as Experiment 2. Runtime: 353 s. The full table is in reports/tuning_logistic_regression_A.csv.

| Configuration | PR-AUC mean | PR-AUC std |
|---|---|---|
| Default (C=1.0, class_weight="balanced") | 0.0334 | 0.0049 |
| Best candidate (C=0.001009, class_weight=None) | 0.0529 | 0.0054 |

Observations (measured):
- The candidate with C=0.985 and class_weight="balanced" reproduces the default result (0.033443).
- All six candidates with class_weight="balanced" (C from 0.07 to 1.14) have a PR-AUC of about 0.0334.
- The nine candidates with class_weight=None have a PR-AUC between 0.0451 and 0.0529. PR-AUC decreases as C increases from 0.001 to about 0.05 and stays at about 0.0451 for C of 3.5 and 14.5.
- The best candidate lies at the lower edge of the searched range for C.

Interpretation (not proven):
- Class weighting seems to hurt the ranking quality of Logistic Regression on feature set A. The reason was not investigated.

Limitations: The best score is the maximum of 15 candidates and is optimistically biased; it is not used for the before/after claim (Decision 11). The optimum for C may lie below 0.001. Even the best candidate is far below default HistGradientBoosting (0.366), so Logistic Regression remains a baseline.



## Experiment 7: Random search for HistGradientBoosting (feature set A), first round

Configuration: 15 random candidates from the HistGradientBoosting search space of Decision 11, scored by PR-AUC on the same 5 folds as Experiment 3. Runtime: 1,777 s. The full table is in reports/tuning_hist_gradient_boosting_A.csv (in this file, class_weight=None is shown as NaN).

| Configuration | PR-AUC mean | PR-AUC std |
|---|---|---|
| Default (Experiment 3) | 0.3658 | 0.0167 |
| Best candidate (class_weight=None, l2=5.73, learning_rate=0.2098, max_iter=113, max_leaf_nodes=109, min_samples_leaf=323) | 0.3130 | 0.0073 |
| Worst candidate (class_weight=None, learning_rate=0.292, max_iter=260, max_leaf_nodes=90, min_samples_leaf=333) | 0.0771 | 0.0679 |

Observations (measured):
- None of the 15 candidates reached the default's PR-AUC; the best is 0.053 lower.
- Sampled min_samples_leaf values ranged from 40 to 495 (default 20); 11 of 15 learning rates were below 0.05 (default 0.1).
- The two worst candidates had mean fit times of 3.9 and 3.4 seconds, against 13 to 40 seconds for the other candidates, and among the highest PR-AUC standard deviations (0.074 and 0.068).

Interpretation (not proven):
- The default region of the parameter space was not covered by 15 random candidates in six dimensions.
- The short fit times of the worst candidates may mean that early stopping ended training too early. This was not tested.

Limitations: The search space was fixed before the first run (Decision 11) and the result led to a second round (Decision 12).

## Experiment 8: HistGradientBoosting one-at-a-time sensitivity (round 2, feature set A)

- Setup: 13 configurations, each changing one setting from the default (Decision 12), same folds and metric.
- Observation (measured): the default reproduced PR-AUC 0.3658 (std 0.0149). Highest were max_leaf_nodes=127 (0.3914, std 0.0134), max_iter=300 (0.3907, std 0.0242) and max_iter=200 (0.3901, std 0.0234). Clearly lower were learning_rate=0.03 (0.2006), class_weight=None (0.1983) and max_leaf_nodes=15 (0.3199). early_stopping=False gave 0.3689.
- Interpretation (not proven): gains of about 0.025 are comparable to the fold-to-fold standard deviation (0.013 to 0.024) and need confirmation on new folds. The early stopping hypothesis for round 1 is not supported (early_stopping=False changed PR-AUC by only 0.003). The very short fit time of class_weight=None (3.2 s) is unexplained; a diagnostic run is planned.
- Limitation: single-factor changes do not show interactions; the best single changes are combined in the next experiment.

## Experiment 9: HistGradientBoosting combined configuration and diagnostic (round 3, feature set A)

- Setup: two configurations, same folds and metric as round 2 (Decision 12).
- Observation (measured): the combined configuration (max_leaf_nodes=127, max_iter=300, early_stopping=False, l2_regularization=1.0) reached PR-AUC 0.4523 (std 0.0108), against 0.3658 for the default and 0.3914 for the best single change. Without class weights and without early stopping the PR-AUC was 0.2140 (std 0.0115), and fit time rose from 3.2 s (Experiment 8) to 9.4 s.
- Interpretation (not proven): the combined gain (+0.087) is larger than the sum of the single gains, which is consistent with an interaction between more leaves and more iterations; this was not tested separately. Early stopping explains the very short fit time of the unweighted run but not its low PR-AUC. Class weights seem to matter for the rare class.
- Limitation: the combined configuration was chosen after looking at results on these same folds, so 0.4523 is optimistically biased. The before/after claim is made on new folds (Decision 11).

## Experiment 10: Random Forest random search (feature set A, 25% stratified subsample)

- Setup: 10 random candidates, 5-fold stratified CV on a stratified 25% subsample of the training set (1,272,524 rows, 1,643 fraud), PR-AUC (Decision 11). Elapsed time 1,218 s.
- Observation (measured): the best candidate (max_depth=10, max_features=sqrt, min_samples_leaf=2, class_weight=None) reached PR-AUC 0.3716 (std 0.0115). The top three candidates (0.3716, 0.3671, 0.3486) all used class_weight=None. The three candidates with class weights reached 0.255 to 0.274.
- Interpretation (not proven): the differences among the top three are within one fold standard deviation. Class weights seem to hurt Random Forest here, but class_weight also differed together with max_depth and min_samples_leaf between candidates, so its effect was not isolated. The effect is opposite to HistGradientBoosting.
- Limitation: scores come from a 25% subsample and are not comparable with the full-data default (0.3904 in Experiment 5). The best of 10 candidates is optimistically biased and is not used for the before/after claim.

## Experiment 11: Before/after comparison of tuned configurations (feature set A, new folds)

- Setup: default and tuned configuration of each model, 5-fold stratified CV on the full training set with a new seed (7), same folds for both configurations, PR-AUC. Paired t-test and Wilcoxon signed-rank test on the five paired differences (assignment 4g). Total elapsed time 19 min 50 s.
- Observation (measured):
  - Logistic Regression: 0.0332 to 0.0525 (mean difference +0.0193, std 0.0026), 5 of 5 folds improved, t-test p = 0.00008, Wilcoxon p = 0.0625.
  - HistGradientBoosting: 0.3671 to 0.4573 (+0.0903, std 0.0118), 5 of 5 folds improved, t-test p = 0.00007, Wilcoxon p = 0.0625.
  - Random Forest: 0.3920 to 0.3869 (-0.0051, std 0.0090), 1 of 5 folds improved, t-test p = 0.28, Wilcoxon p = 0.3125.
  - Fit time per 5-fold CV: HGB 79 s to 179 s, RF 468 s to 421 s, LR 25 s to 18 s.
- Interpretation (not proven): tuning clearly helped HistGradientBoosting and Logistic Regression and did not help Random Forest. The Random Forest configuration was selected on a 25% subsample and may not transfer to the full training set (for example because of the depth limit); this was not tested separately.
- Limitations: with five paired differences the smallest possible two-sided Wilcoxon p-value is 0.0625, so it cannot reach 0.05. CV folds share training rows, so the p-values are likely too small. The tuned configurations were selected on the same training set, so the test set remains the only independent check.

## Experiment 12: Engineered feature sets A2 and D (HistGradientBoosting, default settings)

- Setup: default HistGradientBoosting, 5-fold stratified CV on the training set (seed 42, same folds as Experiments 3 and 5), PR-AUC. A2 is compared with A and D with B using the paired test (Decision 13). Elapsed time 133 s per set.
- Observation (measured): A2 reached PR-AUC 0.4300 against 0.3658 for A (mean difference +0.0642, std 0.0155, 5 of 5 folds improved, t-test p = 0.0008, Wilcoxon p = 0.0625). D reached 0.9972 against 0.8660 for B (+0.1312, std 0.0353, 5 of 5 folds, t-test p = 0.0011, Wilcoxon p = 0.0625).
- Interpretation (not proven): the large gain of D is consistent with the EDA finding that amount equals the old balance in 97.8% of fraud: tree models cannot easily learn the equality of two continuous columns from the raw values, and the explicit flag makes it available. This pattern probably reflects how PaySim generates fraud (accounts are emptied) and may not transfer to real data. The gain of A2 comes from step-derived features; which of hour_of_day and day contributes was not tested.
- Limitations: no feature uses post-transaction balances or labels. The features were designed after an EDA on all rows (including the later test rows), which is a mild design-level information flow. Folds share training rows, so p-values are likely too small, and the smallest possible Wilcoxon p-value with five pairs is 0.0625.

## Experiment 13: Ablation of the engineered features in set D (HistGradientBoosting, default settings)

- Setup: same folds as Experiment 12 (seed 42), PR-AUC, paired comparison against set D (0.9972). Elapsed time 132 s, 177 s and 143 s.
- Observation (measured): D without amount_equals_old_balance reached 0.9239 (difference -0.0733 against D, 0 of 5 folds better, t-test p = 0.003). B plus the two time features reached 0.8991 (-0.0981, p = 0.0001; +0.0331 against B at 0.8660). B plus only amount_equals_old_balance reached 0.9970 (-0.0002, p = 0.20).
- Interpretation (not proven): almost all of the gain of D over B comes from the single flag amount_equals_old_balance, which encodes the EDA finding that amount equals the old balance in 97.8% of fraud and 0% of legitimate rows. The result probably reflects how PaySim generates fraud (accounts are emptied) and should not be read as evidence that real-world fraud is this easy to detect. The other balance relation features recover part of the signal without the flag; their individual contributions were not tested.
- Limitation: the ablation covers three of many possible combinations. Folds share training rows, so p-values are likely too small, and only five pairs are available.

## Experiment 14: Feature selection methods on feature set D (HistGradientBoosting, default settings)

- Setup: selection inside the pipeline, refitted on the training part of each fold (Decision 14). Methods: ANOVA F-test (SelectKBest) and Random Forest impurity importance (SelectFromModel), k = 4 and 8 of 15 columns. Same folds as Experiment 12 (seed 42), PR-AUC, paired comparison against all 15 columns (0.9972).
- Observation (measured): F-test k=4: 0.9943 (-0.0029, p = 0.0013); k=8: 0.9953 (-0.0019, p = 0.0018). Forest importance k=4: 0.9957 (-0.0016, p = 0.012); k=8: 0.9958 (-0.0014, p = 0.014). In all four cases 0 of 5 folds were better than the full set. Elapsed time: 116 s, 63 s, 196 s, 195 s. Columns kept when fitted once on the whole training set (description only): F-test k=4: amount, amount_exceeds_old_balance, amount_equals_old_balance, type_TRANSFER; F-test k=8 adds step, hour_of_day, day, type_PAYMENT to these four columns; forest k=4: oldbalanceOrg, amount_exceeds_old_balance, amount_equals_old_balance, amount_to_old_balance_ratio; forest k=8 adds amount, type_CASH_IN, type_PAYMENT, type_TRANSFER.
- Interpretation (not proven): four columns keep about 99.7% of the PR-AUC of all 15 columns, so the model can be simplified at almost no cost. Both methods keep the two flags built from amount and the old balance. The F-test favours columns with a linear association (time features), the forest favours balance relations. The difference between the two methods at the same k was not tested separately.
- Limitations: PR-AUC is close to its ceiling, so differences of 0.001 to 0.003 have little practical meaning. Folds share training rows, so p-values are likely too small, and only k = 4 and 8 were tried.

## Experiment 15: PCA on feature set D (HistGradientBoosting, default settings)

- Setup: standardized columns of D (15 columns) followed by PCA inside the pipeline, refitted on the training part of every fold (Decision 15). Same folds as Experiment 12 (seed 42), PR-AUC, paired comparison against all 15 columns (0.9972). Elapsed time 109 s, 79 s and 78 s.
- Observation (measured): 3 components: 0.9705 (-0.0267, 0 of 5 folds better, t-test p = 0.006). 6 components: 0.9964 (-0.0008, 1 of 5, p = 0.095). Components keeping 95% of the variance: 0.9974 (+0.0002, 4 of 5, p = 0.32). Fitted once on the whole training set (description only), the cumulative explained variance was 0.9459 with 7 components and 0.9667 with 8 components; the last three components explain almost no variance.
- Interpretation (not proven): with few components the information in the sharp flags is lost, with about 8 components the tree model recovers it from the mixed columns and PCA is indistinguishable from the full set. The nearly empty last components are consistent with the five one-hot columns of type adding up to 1 in every row, which was not verified.
- Limitations: the number of components kept by the 95% setting was not recorded per fold. Folds share training rows, so p-values are likely too small, and only five pairs are available.
- Additional measurement (cell 3 of notebooks/12_pca.ipynb, description only): cumulative explained variance of the 15 components of set D, with PCA fitted once on the whole training set: 0.2381, 0.4276, 0.6149, 0.7292, 0.8251, 0.9145, 0.9459, 0.9667, 0.9839, 0.9935, 0.9978, 0.9993, 1.0, 1.0, 1.0. That is 61.5% with 3 components, 91.5% with 6, 94.6% with 7 and 96.7% with 8, so the 95% rule keeps 8 components.

## Experiment 16: Algorithm comparison on feature set D (new folds, seed 7)

- Setup: 5-fold stratified CV on the full training set with seed 7, same folds for all candidates, PR-AUC. Candidates: Logistic Regression (default), Random Forest (default), HistGradientBoosting (default) and HistGradientBoosting (tuned, Experiment 9). Paired comparisons against the tuned HistGradientBoosting.
- Observation (measured): PR-AUC (std): Logistic Regression 0.9972 (0.0005), Random Forest 0.9970 (0.0015), HistGradientBoosting default 0.9973 (0.0012), tuned 0.9971 (0.0012). ROC-AUC: 0.99973, 0.99855, 0.99901, 0.99966. Recall at 0.5: 0.9968, 0.9957, 0.9957, 0.9956. Precision at 0.5: 0.749, 0.999, 0.974, 0.998. Fit time: 55 s, 502 s, 65 s, 213 s. Tuned HistGradientBoosting against default: -0.00015 (1 of 5 folds better, t-test p = 0.24); against Random Forest: +0.0001 (3 of 5, p = 0.57); against Logistic Regression: -0.00005 (3 of 5, p = 0.90).
- Interpretation (not proven): on set D the problem is nearly saturated, consistent with Experiment 13 where one flag carried almost all of the signal, so the algorithms cannot be separated by PR-AUC. The large precision differences at the threshold 0.5 may come from class weights and probability calibration rather than model quality; this was not tested. Tuning does not help on D, unlike on A (Experiment 11).
- Limitations: PR-AUC is close to its ceiling and differences are far below the fold standard deviation. Folds share training rows and only five pairs are available.

## Experiment 17: Threshold selection on out-of-fold training scores (tuned HistGradientBoosting)

- Setup: out-of-fold scores of the tuned HistGradientBoosting on the training set (5 folds, seed 42) for feature sets D and A (Decisions 17 and 18). Two rules: highest recall with precision of at least 0.90, and maximum F1. Elapsed time 282 s and 221 s for the first run.
- Observation (measured): Set D, precision rule: threshold 0.000308, precision 0.905, recall 0.996, 7,234 alerts; F1 rule: threshold 0.99985, precision 1.000, recall 0.995, F1 0.997, 6,536 alerts. Set A, precision rule: threshold 0.995, precision 0.901, recall 0.306, 2,234 alerts; F1 rule: threshold 0.991, precision 0.739, recall 0.366, F1 0.489, 3,251 alerts. At the threshold 0.5, set A had precision 0.034 and recall 0.776; the out-of-fold PR-AUC was 0.4519 for A and 0.9969 for D.
- Interpretation (not proven): for D the precision rule is degenerate because recall hardly changes (Decision 18). Without balance information (A) a precision of 0.90 is reachable only at about one third of the recall. The very high thresholds are consistent with class weights inflating the predicted probabilities, which was not tested.
- Limitations: thresholds depend on the calibration of this specific model and on the training distribution. The F1 rule was added after the first out-of-fold results were seen (before the test set was used).

## Experiment 18: Final evaluation on the test set (tuned HistGradientBoosting, sets D and A)

- Setup: the two configurations of Decision 16 were trained once on the full training set (5,090,096 rows) and evaluated once on the test set (1,272,524 rows, 1,643 fraud) with the thresholds fixed in Experiment 17 (Decisions 17 and 18). Nothing was changed after seeing the test result. Training and scoring took 53 s for D and 46 s for A.
- Observation (measured): Set D: PR-AUC 0.9981, ROC-AUC 0.9998; at the F1-optimal threshold TP 1,639, FP 0, FN 4 (precision 1.000, recall 0.9976, F1 0.9988); at the precision rule threshold FP 183 (precision 0.8996); at 0.5 FP 6, FN 4. Set A: PR-AUC 0.4311, ROC-AUC 0.9730; at the F1-optimal threshold TP 551, FP 254, FN 1,092 (precision 0.684, recall 0.335, F1 0.450); at the precision rule threshold precision 0.885, recall 0.275; at 0.5 TP 1,306, FP 42,466 (precision 0.030, recall 0.795). The rule-based isFlaggedFraud flag marked no test row (TP 0, FP 0, FN 1,643). The chance level of PR-AUC is 0.0013.
- Interpretation (not proven): the test results agree with cross-validation (D 0.997 and A about 0.45). The result for D reflects how PaySim generates fraud and does not predict performance on real data. Set A is the more conservative estimate. The precision rule gave slightly lower precision on the test set than the 0.90 target, as expected for thresholds fitted on out-of-fold scores. That the flag marked no test row is consistent with its 16 flagged transactions all lying in the training set; this was not checked row by row.
- Limitations: the test set contains 1,643 fraud cases, so recall and precision estimates have sampling uncertainty that was not quantified here (it is quantified in Experiment 19). Only the tuned HistGradientBoosting was evaluated on the test set; Logistic Regression and Random Forest are compared by cross-validation only (Experiment 16).

## Experiment 19: Bootstrap confidence intervals of the test metrics

- Question: How much do the test-set metrics of Experiment 18 depend on which rows happen to be in the test set?
- Method: 1,000 bootstrap samples of 1,272,524 rows drawn with replacement from the test rows (seed 42). Thresholds fixed from Experiment 17, scores from Experiment 18, no refitting. Intervals are the 2.5th and 97.5th percentiles. Code: src/fraud_detection/bootstrap.py, notebooks/16_bootstrap_ci.ipynb, reports/test_bootstrap_ci.csv.
- Measured: The point estimates reproduce Experiment 18. Set D at the maximum-F1 threshold: recall 0.9976 (0.9950 to 1.0000), F1 0.9988 (0.9975 to 1.0000), precision 1.0000 (1.0000 to 1.0000); PR-AUC 0.9981 (0.9958 to 1.0000). Set A at the maximum-F1 threshold: precision 0.6845 (0.6525 to 0.7155), recall 0.3354 (0.3122 to 0.3569), F1 0.4502 (0.4257 to 0.4727); PR-AUC 0.4311 (0.4081 to 0.4533). Precision-at-least-0.90 rule: precision 0.8996 (0.8867 to 0.9134) for D and 0.8845 (0.8566 to 0.9108) for A. Run time: 592 s for D and 508 s for A.
- Interpretation (not proven): The recall interval of A is about nine times wider than that of D because A misses 1,092 fraud cases and D only 4. The precision shortfall below 0.90 is within sampling noise. The estimates of the tuned model on A from the training data lie close to the upper end of the test interval (0.4081 to 0.4533): 0.4523 in cross-validation with seed 42 (Experiment 9), 0.4519 out of fold (Experiment 17) and 0.4573 on the seed 7 folds (Experiment 11), against a test value of 0.4311. The first two are inside the interval and the third is slightly above it. All three are higher than the test value, possibly because the settings were selected on the training data; this was not tested.
- Limitations: The interval of D's precision is degenerate (no false alert on the test set), so it understates the uncertainty; the rule of three gives a lower limit of about 0.998. Rows are resampled independently, although rows of the same account may be related. The intervals describe test-set sampling only, not the variation from training, tuning or the random split.