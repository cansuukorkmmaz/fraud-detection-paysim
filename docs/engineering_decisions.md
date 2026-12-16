# Engineering Decisions

## Decision 1: Dataset selection
- Problem: Choose a fraud dataset that can satisfy every assignment requirement.
- Chosen: PaySim (Kaggle ealaxi/paysim1).
- Alternatives considered: ULB credit card fraud dataset (anonymized PCA features, no categorical features), insurance or e-commerce fraud datasets (need domain knowledge).
- Reason: Interpretable columns, a natural categorical feature (transaction type), natural class imbalance.
- Consequences: Synthetic data, large size (about 494 MB CSV), leakage risk in balance columns.

## Decision 2: Development environment
- Problem: Choose where to develop.
- Chosen: Local development on a home machine with VS Code, a venv, and Jupyter notebooks.
- Alternatives considered: GitHub Codespaces, Google Colab, Kaggle Notebooks, USB-based work.
- Reason: Working at school is no longer required, so a local setup is simpler and has no usage quota.
- Consequences: Work is tied to one machine. GitHub serves as the backup for code.


## Decision 3: Code organization
- Problem: Decide how EDA and preprocessing code is organized.
- Chosen: Reusable named functions in src/fraud_detection, called from notebooks. Function names follow the instructor's HW1 style (for example load_and_clean, missing_value_report, detect_outliers_iqr, detect_outliers_zscore).
- Alternatives considered: Notebook-only code.
- Reason: Matches the instructor's expectations, makes unit testing possible, and reduces data leakage risk from out-of-order cell execution.
- Consequences: Slightly more setup work than a single notebook.


## Decision 4: Data loading strategy
- Problem: Load a 494 MB CSV (about 6.3 million rows) efficiently.
- Chosen: Load the full file with explicit compact dtypes, then measure memory use.
- Alternatives considered: Default dtypes, random sampling, chunked reading.
- Reason: Random sampling risks losing the rare fraud class. Chunking complicates every analysis.
- Consequences: Depends on available RAM. If memory is insufficient, switch to stratified sampling that keeps all fraud rows, and document it.


## Decision 4 outcome
- The full dataset was loaded with explicit dtypes and used about 1,043 MB of memory on a 16 GB machine. Full loading is kept; sampling is not needed.

## Decision 5: Algorithm selection (planned, may be revised)
- Problem: Choose at least three algorithms for the comparison.
- Chosen: Logistic Regression, Random Forest, and HistGradientBoostingClassifier.
- Alternatives considered: SVM and k-NN (too slow on millions of rows), a single Decision Tree (weaker baseline than the ensemble).
- Reason: Three different model families, suitable for imbalanced tabular data, and computationally feasible.
- Consequences: Hyperparameter search for three models is costly, so tuning may use a stratified subset.

## Decision 6: Balance columns
- Problem: The four balance columns (oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest) may leak the target. The dataset author states that detected fraud is cancelled. In our data, amount equals oldbalanceOrg in 97.8% of fraud and in none of the legitimate transactions, and the rule oldbalanceOrg - amount = newbalanceOrig holds for 99.45% of fraud but only 9.9% of legitimate TRANSFER and CASH_OUT transactions. In about 90% of legitimate TRANSFER and CASH_OUT transactions the amount exceeds the sender's old balance. The cause is unknown.
- Alternatives considered: (A) exclude all four columns; (B) include only the old balances, which are known before the transaction; (C) include all four.
- Chosen: Main models use feature set A (no balance columns), as promised in the proposal. Sets B and C are run as separate experiments with the same models and the same split, and results are reported side by side.
- Reason: New balances describe the outcome of the transaction and are not available when the decision is made. Old balances are available, but their relation to the amount may be a simulator artifact. Including a leaking feature inflates scores, while excluding a harmless one only lowers them, so excluding is the cheaper mistake.
- Consequences: Set A has few raw features (step, type, amount), so feature engineering is needed. The A/B/C comparison also feeds the feature selection and PCA work. If B or C score very high, this is reported as possibly specific to the simulator.

## Decision 7: Handling 6 million rows and the data split
- Problem: The dataset has 6,362,620 rows and only 8,213 fraud cases (0.129%). We must decide whether to use all rows or a sample, how to keep the fraud cases, and how to split the data. Fraud counts per period are almost constant (2,791 early, 2,724 middle, 2,698 late) while transaction volume drops about tenfold in the late period, so the fraud rate is 0.087%, 0.095%, and 0.879%.
- Alternatives considered: Use all rows or a sample; stratified random split or time-based split.
- Chosen: EDA uses all rows. The data is split once with a stratified random split on isFraud (fixed random seed), and the test set is never resampled, so it keeps the natural fraud rate. Training first uses all training rows. If training or tuning is too slow, we keep all fraud rows and sample legitimate rows, in the training data only. Cross-validation is stratified and runs inside the training data. A time-based split (early and middle for training, late for testing) is an additional robustness check.
- Reason: A stratified split keeps the fraud rate equal in training and test, so scores are comparable. Precision and PR-AUC depend on the fraud rate, so they are only meaningful on data with the natural rate. Most senders appear once (only 9,298 of 6,353,307 sender accounts have more than one transaction), so the usual risk of the same customer appearing in training and test is small.
- Consequences: In the time-based check the test fraud rate (about 0.88%) differs from training (about 0.09%), so precision and PR-AUC are not directly comparable with the main results; recall and ROC-AUC are emphasized there. Downsampling during tuning may change the best hyperparameters slightly, and this is reported.
- Status update: the time-based split robustness check was not run. The required assignment items and the single test evaluation were given priority before the deadline. The report lists it as a limitation (Section 6).

## Decision 8: Outlier handling
- Problem: IQR and z-score flag many rows as outliers, and many of them are fraud. For amount, the IQR rule flags 338,078 rows including 3,854 fraud cases (46.9% of all fraud). For oldbalanceOrg, it flags 1,112,507 rows including 4,966 fraud cases (60.5% of all fraud).
- Alternatives considered: Delete outliers; clip them to the IQR or z-score limit; keep them unchanged; apply a log transformation.
- Chosen: Outliers are detected with both methods and reported, but not deleted. Amount and balance columns get a log1p transformation for models that are sensitive to scale (Logistic Regression).
- Reason: Deleting outliers would remove about half of the fraud cases, which are the rarest and most valuable rows. Outliers here are mostly large legitimate accounts or large fraudulent amounts, not recording errors (no negative or missing values exist).
- Consequences: Tree-based models (Random Forest, Gradient Boosting) are not affected by monotonic transformations, so the transformation matters mainly for Logistic Regression. The two outlier methods disagree strongly (z-score flags far fewer rows), and this difference is discussed in the report.

## Decision 9: Columns not used as model inputs
- Problem: nameOrig and nameDest are identifiers, and isFlaggedFraud is a rule-based flag.
- Alternatives considered: One-hot or frequency encoding of the IDs; a merchant flag derived from nameDest; history features per account; using isFlaggedFraud as a feature.
- Chosen: nameOrig, nameDest, and isFlaggedFraud are not used as model inputs for now. isFlaggedFraud is used only as a baseline: it flags 16 transactions, all fraud (100% precision), and detects about 0.19% of fraud.
- Reason: nameOrig has 6,353,307 distinct values in 6,362,620 rows, so a model cannot learn from it. isFlaggedFraud is 1 in only 16 rows and derives from amount and type. A merchant recipient (nameDest starting with M) occurs in exactly the PAYMENT rows (2,151,495 rows, verified row by row), and no fraud occurs there, so a merchant flag adds nothing beyond type.
- Consequences: Possible account history signal is not used, and building history features would require using only past transactions to avoid leakage. This decision can be revisited after the first model results.


## Decision 10: Preprocessing pipeline and feature sets
- Problem: Decide which columns enter the models and how they are encoded and scaled (assignment items 3e and 3f) without leaking test information.
- Alternatives considered: Scaling and encoding before the split; label encoding for type; scaling for every model; adding engineered features before a baseline exists.
- Chosen: Split first (Decision 7), then fit all transformers on the training data only, inside scikit-learn ColumnTransformer objects. The type column is one-hot encoded (five categories). For Logistic Regression, amount and balance columns get log1p followed by standardization, and step is standardized. Tree-based models receive unscaled numeric columns. Feature set A (step, amount, type) is the main set; B adds oldbalanceOrg and oldbalanceDest; C adds all four balance columns (Decision 6).
- Reason: Fitting on all data would leak test statistics into training. Label encoding would imply an order among transaction types. Tree-based models are not sensitive to scaling or monotonic transformations. Engineered features are added only after a baseline exists, so that their benefit can be measured.
- Consequences: Feature set A has only three raw inputs, so baseline performance may be limited and feature engineering will probably be needed. No imputer is used because no missing values were found (to be stated in the report). For merchant recipients (nameDest starting with M, which are exactly the PAYMENT rows, 2,151,495 rows), both destination balance columns are 0 in 100% of rows, against 13.1% zero old destination balances for other recipients. The dataset documentation states that merchant balances are not tracked, so these zeros are treated as a placeholder, not as real balances. They are kept as 0 without imputation, because no real value exists and type already identifies these rows. nameOrig, nameDest, and isFlaggedFraud are excluded (Decision 9).


## Decision 11: Hyperparameter tuning protocol
- Problem: Assignment items 4e to 4g require hyperparameter tuning, a before/after comparison with a hypothesis test, and the best parameter sets. Tuning many candidates on the same data and then reporting the best cross-validation score is optimistic (selection bias).
- Alternatives considered: Grid search; random search; Bayesian optimization; nested cross-validation; tuning on a subsample.
- Chosen: Random search (scikit-learn RandomizedSearchCV) with 5-fold stratified cross-validation on the training set only, scored by PR-AUC (average precision). For Logistic Regression and HistGradientBoosting the folds are the same as for the default models. Number of candidates: 15 for Logistic Regression, 15 for HistGradientBoosting, and 10 for Random Forest (n_estimators fixed at 100 during the search). The Random Forest search uses a stratified 25% subsample of the training set that keeps the natural fraud rate (about 1,640 fraud cases); the final Random Forest is trained on the full training set. Search spaces are defined in src/fraud_detection/tuning.py. Feature set A (main set, Decision 6) is tuned. Before/after comparison: (1) default and tuned configurations are re-evaluated on five new folds (different seed) of the training set, and a paired t-test and a Wilcoxon signed-rank test are applied to the per-fold PR-AUC differences; (2) the best model is evaluated once on the test set, default versus tuned, both trained on the full training set.
- Reason: Random search covers wide ranges with a fixed budget and works well when only a few hyperparameters matter. Grid search wastes budget on unimportant parameters. Bayesian optimization needs extra libraries and sequential runs. Nested cross-validation is too expensive (one 5-fold Random Forest run takes about 7 minutes). The test set stays untouched until the final evaluation. The subsample keeps the natural fraud rate so that PR-AUC values stay comparable.
- Consequences: The best cross-validation score of the search is optimistically biased and is not used for the before/after claim. Re-evaluation on new folds of the same training data reduces but does not remove this bias. Five paired differences give a test with low power. The Random Forest search may be noisier because of the subsample.


## Decision 12: Second-round search for HistGradientBoosting
- Problem: In the first round (Decision 11), the best of 15 random candidates (PR-AUC 0.3130) was lower than the default configuration (0.3658). None of the 15 candidates was close to the default value of min_samples_leaf (the smallest sampled value was 40, the default is 20), and 11 of the 15 had a learning rate below 0.05 (the default is 0.1). With 15 candidates in a six-dimensional space the region around the default was not covered.
- Alternatives considered: More random candidates; narrower random ranges around the default; a single-parameter sensitivity search around the default; reporting that tuning did not help.
- Chosen: A single-parameter sensitivity search around the default configuration (HGB_SENSITIVITY_GRID in src/fraud_detection/tuning.py): the default plus 12 single changes (learning_rate 0.03 and 0.3; max_leaf_nodes 15, 63, and 127; min_samples_leaf 5 and 100; class_weight None; max_iter 200 and 300; l2_regularization 1.0; early stopping off). Same folds as before, scored by PR-AUC. If at least one change raises the mean PR-AUC above the default's, one combined configuration with all such changes is evaluated once in the same way. The first-round result is reported as it is.
- Reason: The default must be part of the comparison so that gains and losses are measured on the same folds. A single-parameter search is cheap (13 runs) and shows which hyperparameters matter. The early-stopping change tests the observation that the two worst first-round candidates had very short fit times, which may mean that training stopped early. This change of protocol was made after looking at results and is documented as such.
- Consequences: Two rounds mean more configurations were looked at (15 + 12 + at most 1), so the selection bias of the best score grows; the before/after claim still uses new folds and the test set as in Decision 11. A single-parameter search ignores interactions between hyperparameters and may miss better combinations. The same approach may be used for Random Forest.

## Decision 13: Engineered features and feature sets A2 and D
- Problem: Feature set A has only three raw inputs (step, amount, type), which is too few for feature selection and PCA (assignment part 5).
- Alternatives considered: Selecting features only among the raw columns of set B or C; adding engineered features to A without separating them by information source; including a feature built from the post-transaction balances (old balance minus amount minus new balance).
- Chosen: Add two feature sets. A2 is A plus the time features hour_of_day and day (derived from step). D is B plus the time features and four balance relation features built from amount and oldbalanceOrg (orig_balance_is_zero, amount_exceeds_old_balance, amount_equals_old_balance, amount_to_old_balance_ratio). No feature uses newbalanceOrig or newbalanceDest. Set C stays a separate sensitivity experiment.
- Reason: Any feature built from oldbalanceOrg carries the information of set B, so it is not counted as an improvement of set A. The balance relations are motivated by the EDA: amount equals the old balance in 97.8% of fraud and 0% of legitimate transactions, and about 90% of legitimate TRANSFER and CASH_OUT amounts exceed the old balance.
- Consequences: Results for D must be read as "set B plus transformations", not as a feature-engineering gain over A. The strong pattern may reflect how the simulator generates fraud and may not hold in real data. Whether old balances are available before the transaction completes in a real system is an assumption (the dataset documentation states that detected fraud is cancelled, which affects the new balances).

## Decision 14: Feature selection methods and protocol
- Problem: Assignment part 5 requires at least two feature selection methods compared quantitatively. Selecting features on the whole training set and then cross-validating on the same rows would let the selection see the evaluated rows (selection leakage).
- Alternatives considered: Mutual information (very slow on 4 million rows with continuous features); recursive feature elimination (requires many full model fits); permutation importance (computed after fitting, not suited to a pre-model step); selection on the whole training set before cross-validation.
- Chosen: Two methods inside the modeling pipeline, refitted on the training part of every fold: (1) a filter, SelectKBest with the ANOVA F-test; (2) an embedded method, SelectFromModel with the impurity importance of a small Random Forest (30 trees, max depth 8, class_weight balanced). Both keep the top k features after preprocessing, k = 4 and k = 8, of the 15 columns of set D (10 numeric columns and 5 one-hot columns of type). The classifier is HistGradientBoosting with default settings, evaluated on the same folds as Experiment 12, and compared with all 15 columns of D using the paired comparison.
- Reason: Both methods are fast enough for 5 million rows and rank features by different principles (linear association against model-based importance). Putting the selector inside the pipeline guarantees that each fold selects on its training part only.
- Consequences: The F-test measures linear association and may undervalue features that matter only in combination. Which columns were selected is reported from one fit on the whole training set for description only; scores come only from the per-fold fits. PCA is treated separately (next decision).

## Decision 15: PCA protocol
- Problem: Assignment part 5 requires a quantitative comparison of PCA with the other feature sets.
- Alternatives considered: PCA fitted on the whole training set before cross-validation; PCA only for Logistic Regression; kernel or sparse PCA.
- Chosen: PCA inside the pipeline on the 15 standardized columns of set D (preprocessing with scaling, log1p on heavy-tailed columns), refitted on the training part of every fold, followed by HistGradientBoosting with default settings. Three settings: 3 components, 6 components, and the smallest number of components that keeps 95% of the variance. Same folds as Experiment 12, compared with all 15 columns of D (paired comparison). The explained variance of each component is reported from one fit on the whole training set for description only.
- Reason: PCA is sensitive to scale, so the columns are standardized first; fitting it inside the folds prevents leakage from the held-out part. HistGradientBoosting keeps the comparison with Experiments 12 and 14 direct.
- Consequences: PCA components mix columns, so the sharp binary flags built from amount and old balance may lose their separating power for tree models; this is a hypothesis, not a result. Components are not directly interpretable.

## Decision 16: Final configurations and test protocol
- Problem: Which model and feature set are evaluated on the test set, and how, without selecting on the test set. On feature set D the four candidates are statistically indistinguishable in PR-AUC (Experiment 16); on feature set A the tuned HistGradientBoosting is far ahead (Experiments 3, 5 and 11).
- Alternatives considered: Evaluating all candidates on the test set and picking the best (selection on test); choosing the highest mean PR-AUC on D (HistGradientBoosting with default settings, difference not significant); reporting only D.
- Chosen: Two configurations are fixed before the test set is used: (1) the main configuration, tuned HistGradientBoosting (Experiment 9) on feature set D; (2) the conservative configuration, tuned HistGradientBoosting on feature set A (no balance information). Each is trained on the full training set and evaluated once on the test set. The classification threshold is chosen on out-of-fold predictions of the training set, never on the test set. Logistic Regression and Random Forest are reported with cross-validation only. The test set also reports the trivial baselines and the isFlaggedFraud rule.
- Reason: On D, PR-AUC does not separate the algorithms (p >= 0.24), so the choice is a tie-break by precision at the threshold 0.5 (tuned HistGradientBoosting 0.998 against 0.974 for the default and 0.749 for Logistic Regression), speed (213 s against 502 s for Random Forest) and consistency with the before/after comparison of assignment 4g. This tie-break is a judgment, not a measured superiority. Reporting A beside D keeps a result that does not depend on the old-balance flag.
- Consequences: The D result describes how PaySim generates fraud (accounts are emptied) and should not be read as the expected performance on real data. That Logistic Regression matches the other models on D shows that the gain comes from the engineered feature, not from the algorithm.
- Update to Decisions 11 and 12: these decisions planned to compare the default and the tuned model on the test set. This was not done. The before/after comparison was made on new cross-validation folds (seed 7) with paired tests (Experiment 11), so that the test set stayed untouched until the final evaluation. On the test set only the tuned HistGradientBoosting was evaluated, in two configurations (feature sets D and A). Logistic Regression and Random Forest were compared by cross-validation only.

## Decision 17: Threshold selection
- Problem: Precision at the default threshold 0.5 varies strongly between models and says little about their quality; the final configurations need an explicit operating threshold that is not chosen on the test set.
- Alternatives considered: The default threshold 0.5; the threshold with the highest F1; a threshold chosen on the test set.
- Chosen: For each final configuration, out-of-fold scores are produced on the training set (5 stratified folds, seed 42). The threshold is the one with the highest recall among those with precision of at least 0.90 on these scores; among ties the largest threshold is used. The same rule is applied to both configurations.
- Reason: In fraud screening every alert costs analyst time, so a minimum share of real fraud among alerts is required, and recall is maximized under that condition. The value 0.90 is a judgment, not a measured optimum. Out-of-fold scores come from models that did not see the row, and the test set is not touched.
- Consequences: For the configuration without balance information (A) a precision of 0.90 may only be reachable at a low recall; this is reported as it is. A different minimum precision gives a different operating point, so the precision-recall curve is shown in the report as well.


## Decision 18: Second threshold rule (F1-optimal)
- Problem: The precision-constrained rule of Decision 17 gave a degenerate threshold for feature set D: 0.000308 with 7,234 alerts, against 0.5 with about 6,556 alerts, for a recall gain of 0.0006 (about 4 frauds) at about 680 extra false alerts. When recall is nearly constant, the rule moves to the extreme.
- Alternatives considered: Raising the minimum precision for D only (a configuration-specific parameter chosen after seeing the result); using 0.5; replacing the rule of Decision 17.
- Chosen: Keep the rule of Decision 17 and add a second, parameter-free rule: the threshold that maximizes F1 on the out-of-fold scores of the training set (largest threshold among ties). Both rules are applied to both final configurations and both operating points are reported on the test set.
- Reason: The F1 rule does not depend on a value picked by the author and avoids the extreme threshold. This change was made after looking at out-of-fold results on the training set and before the test set was used; this is stated here for transparency.
- Consequences: The report shows two operating points per configuration. For D the precision-constrained point is reported as a degenerate case, not as a recommendation.