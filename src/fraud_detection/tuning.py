# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Hyperparameter search spaces and search helpers (Decisions 11 and 12)."""

import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from fraud_detection.split import RANDOM_STATE

# Parameter names start with "model__" because the estimator is a Pipeline whose
# last step is called "model".
SEARCH_SPACES = {
    "logistic_regression": {
        "model__C": loguniform(1e-3, 1e2),
        "model__class_weight": ["balanced", None],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_leaf_nodes": randint(15, 128),
        "model__min_samples_leaf": randint(20, 500),
        "model__l2_regularization": loguniform(1e-3, 10),
        "model__max_iter": randint(100, 301),
        "model__class_weight": ["balanced", None],
    },
    "random_forest": {
        "model__min_samples_leaf": randint(1, 51),
        "model__max_depth": [None, 10, 20, 30],
        "model__max_features": ["sqrt", 0.5, 1.0],
        "model__class_weight": ["balanced", "balanced_subsample", None],
    },
}

# Second-round search for HistGradientBoosting (Decision 12): the default
# configuration plus single-parameter changes around the default values.
# An empty dict means "all defaults". Parameters that are not listed keep their default.
HGB_SENSITIVITY_GRID = [
    {},
    {"model__learning_rate": [0.03, 0.3]},
    {"model__max_leaf_nodes": [15, 63, 127]},
    {"model__min_samples_leaf": [5, 100]},
    {"model__class_weight": [None]},
    {"model__max_iter": [200, 300]},
    {"model__l2_regularization": [1.0]},
    {"model__early_stopping": [False]},
]

# Round 2 follow-up: one combined configuration of the settings that beat the default,
# and one diagnostic configuration that checks whether the very short fit time of
# class_weight=None was caused by early stopping.
HGB_COMBINED_GRID = [
    {
        "model__max_leaf_nodes": [127],
        "model__max_iter": [300],
        "model__early_stopping": [False],
        "model__l2_regularization": [1.0],
    },
    {
        "model__class_weight": [None],
        "model__early_stopping": [False],
    },
]

def run_random_search(
    model,
    param_distributions,
    X,
    y,
    n_iter=20,
    n_splits=5,
    random_state=RANDOM_STATE,
    n_jobs=1,
):
    """Run a random hyperparameter search scored by PR-AUC (average precision).

    The folds are built with the same settings as cross_validate_model, so every
    candidate is evaluated on exactly the same folds as the default model.
    The model is not refitted on the full data after the search.

    Args:
        model: An unfitted scikit-learn Pipeline.
        param_distributions: Dict of parameter names to lists or distributions.
        X: Input DataFrame (training data only).
        y: Target Series.
        n_iter: Number of random candidates.
        n_splits: Number of stratified folds.
        random_state: Seed for the folds and for sampling candidates.
        n_jobs: Number of candidates evaluated in parallel.

    Returns:
        The fitted RandomizedSearchCV object.
    """
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        model,
        param_distributions,
        n_iter=n_iter,
        scoring="average_precision",
        cv=folds,
        random_state=random_state,
        n_jobs=n_jobs,
        refit=False,
    )
    search.fit(X, y)
    return search


def run_grid_search(
    model,
    param_grid,
    X,
    y,
    n_splits=5,
    random_state=RANDOM_STATE,
    n_jobs=1,
):
    """Evaluate every configuration of a parameter grid, scored by PR-AUC.

    Uses the same folds as run_random_search and cross_validate_model. The model
    is not refitted on the full data after the search.

    Args:
        model: An unfitted scikit-learn Pipeline.
        param_grid: A dict or a list of dicts mapping parameter names to lists.
            An empty dict in the list stands for the default configuration.
        X: Input DataFrame (training data only).
        y: Target Series.
        n_splits: Number of stratified folds.
        random_state: Seed for the folds.
        n_jobs: Number of configurations evaluated in parallel.

    Returns:
        The fitted GridSearchCV object.
    """
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = GridSearchCV(
        model,
        param_grid,
        scoring="average_precision",
        cv=folds,
        n_jobs=n_jobs,
        refit=False,
    )
    search.fit(X, y)
    return search


def search_results_table(search):
    """Return the search results as a DataFrame sorted from best to worst.

    Columns: rank, mean PR-AUC, std PR-AUC, mean fit time in seconds, and one
    column per tuned parameter (without the 'model__' prefix). A parameter value of
    None is shown as the text "None", and a parameter that was not changed in a
    configuration is shown as "default".
    """
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(
        {
            "rank": results["rank_test_score"],
            "pr_auc_mean": results["mean_test_score"],
            "pr_auc_std": results["std_test_score"],
            "fit_seconds": results["mean_fit_time"],
        }
    )
    records = [
        {name.replace("model__", ""): ("None" if value is None else value) for name, value in p.items()}
        for p in results["params"]
    ]
    params = pd.DataFrame(records).fillna("default")
    return pd.concat([table, params], axis=1).sort_values("rank").reset_index(drop=True)