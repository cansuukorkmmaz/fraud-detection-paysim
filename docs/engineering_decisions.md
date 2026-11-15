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