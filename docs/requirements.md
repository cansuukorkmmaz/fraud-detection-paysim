# Requirements

Each item maps to a section of the course assignment. An item is complete only when its acceptance criterion is met by actual code output.

## 1. Project Overview
- 1a-c: Motivation, planned techniques, dataset summary. All dataset numbers come from code output.

## 2. Exploratory Data Analysis
- 2a-b: Dataset shape and a feature table (meaning and type) covering all 11 columns.
- 2c: Descriptive statistics (count, mean, std, min, 25%, 50%, 75%, max, IQR) for every numeric feature.
- 2d-e: At least 5 charts of at least 3 different types, each with title and axis labels. Follows the instructor's Lec3 material and homework.

## 3. Data Preprocessing
- 3a-b: Missing value count and percentage per feature, with documented handling.
- 3c-d: At least 2 outlier detection methods, with counts per method and documented handling.
- 3e-f: Scaling and encoding decisions documented per feature, fitted on training data only.

## 4. Machine Learning Algorithms
- 4a-b: At least 3 algorithms with selection rationale and pros/cons comparison.
- 4c: Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix, with formulas. Accuracy is never used alone.
- 4d-f: Implementation description, tunable hyperparameters, chosen optimization method.
- 4g: Quantitative before/after comparison, at least one hypothesis test on cross-validation scores, best parameter sets.
- 4h: Best algorithm discussion.

## 5. Performance Improvements
- 5a: At least 2 feature selection methods compared quantitatively.
- 5b-c: PCA results compared quantitatively, with discussion.

## Engineering Requirements
- Same data split and cross-validation scheme for all model comparisons.
- Fixed random seeds for reproducibility.
- All transformations fitted on training data only.
- Unit tests for important functions.
- Code, report, and experiment results stay consistent.

## Known Risks
- Four balance columns may leak the target (fraudulent transactions are cancelled according to the dataset author). Excluding them leaves few features, which affects feature selection and PCA. Resolution is decided after EDA.


## Instructor Expectations (from Lec3 notebook and HW1)
- EDA follows the Lec3 pattern: structure, quality (duplicates, missing values, recording errors), content (question-driven plots).
- Outlier detection uses IQR and z-score methods.
- Hypothesis testing and bootstrap confidence intervals are expected statistical tools.
- Reusable, named functions are preferred over ad-hoc notebook code.
- Any use of generative AI must be declared in a comment at the top of the submitted file (HW1 rule; confirm the rule for the final project).
- The IQR must be reported explicitly because describe() does not provide it.
- Sampling must preserve the rare fraud class (stratified sampling or full load).