# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Hyperparameter search spaces and random search helpers (Decision 11)."""

import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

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


def search_results_table(search):
    """Return the search results as a DataFrame sorted from best to worst.

    Columns: rank, mean PR-AUC, std PR-AUC, mean fit time in seconds, and one
    column per tuned parameter (without the 'model__' prefix).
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
    params = pd.DataFrame(list(results["params"]))
    params.columns = [name.replace("model__", "") for name in params.columns]
    return pd.concat([table, params], axis=1).sort_values("rank").reset_index(drop=True)