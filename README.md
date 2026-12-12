# Fraud Detection on PaySim

Machine learning pipeline that detects fraudulent transactions in the PaySim mobile money simulation
(6.36 million transactions, 0.129% fraud). Built for an Introduction to Data Science course project.

The focus is on correct evaluation of a highly imbalanced problem: no data leakage, all preprocessing
inside pipelines, PR-AUC as the main metric, and a test set used exactly once.

## Key results

| Configuration | Test PR-AUC | Precision | Recall | Note |
|---|---|---|---|---|
| Tuned HistGradientBoosting, feature set D | 0.998 | 1.000 | 0.998 | Uses an engineered flag `amount_equals_old_balance` |
| Tuned HistGradientBoosting, feature set A | 0.431 | 0.684 | 0.335 | Only `step`, `amount`, `type`; the conservative estimate |

Precision and recall are measured at the F1-optimal threshold chosen on out-of-fold training scores.
Chance level for PR-AUC is 0.0013.

95% bootstrap intervals on the test set: set D recall 0.995 to 1.000; set A PR-AUC 0.408 to 0.453
and recall 0.312 to 0.357.

**Read the first row with care.** Almost all of its signal comes from one feature: the amount equals the
sender's old balance. In PaySim, fraudsters empty the account, which is probably a simulator artifact and
not a property of real fraud. Set A is the more realistic estimate. See the limitations in the report.

## What is in the project

- Data checks and EDA of all 6.36 million rows (6 figures, IQR and z-score outlier analysis).
- Leakage control: the post-transaction balances are excluded from the main models.
- Three algorithms: Logistic Regression, Random Forest, HistGradientBoosting, compared by stratified
  5-fold cross-validation.
- Hyperparameter search (random and grid) with a before/after comparison on new folds,
  paired t-test and Wilcoxon test.
- Feature engineering with an ablation, two feature selection methods (F-test, forest importance) and PCA,
  all fitted inside the cross-validation pipeline.
- Threshold selection on out-of-fold scores, then one single evaluation on the held-out test set,
  with bootstrap confidence intervals.
- 18 documented engineering decisions and 19 experiment records, 79 unit tests.

## Project structure

```text
src/fraud_detection/   reusable code (loading, quality, split, preprocessing, features, modeling,
                       tuning, comparison, selection, reduction, threshold, evaluation, bootstrap)
tests/                 unit tests for every module
notebooks/             01-16, one notebook per stage, in order
reports/               result tables (CSV) and reports/figures/ (PNG)
docs/                  requirements, engineering decisions, experiment log, AI usage log
data/                  raw data, not in the repository
```

## How to run

1. Download `PS_20174392719_1491204439457_log.csv` from
   [Kaggle: PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) and place it at
   `data/raw/PS_20174392719_1491204439457_log.csv`.
2. Create the environment and install the project (Python 3.13):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

3. Run the tests:

```powershell
python -m pytest
```

4. Open the notebooks in `notebooks/` in numeric order. Some cross-validation cells take several minutes
   (Random Forest about 8 minutes, bootstrap about 10 minutes per configuration) and the full dataset
   needs about 1 GB of memory (16 GB RAM recommended).

All random seeds are fixed (42, and 7 for the fresh folds of the before/after comparison).

## Documentation

- `docs/engineering_decisions.md`: why each technical choice was made.
- `docs/experiment_log.md`: every experiment with measured results, interpretation and limitations.
- `docs/ai_usage_log.md`: where AI assistance was used.

## AI assistance

Claude (Anthropic) was used as a mentor and development partner for planning, code drafting and
documentation. All code was run, checked and tested by the author. See `docs/ai_usage_log.md`.

## Data

PaySim is a synthetic dataset by Lopez-Rojas et al., published on Kaggle. It is not included in this repository.