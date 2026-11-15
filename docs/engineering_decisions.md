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