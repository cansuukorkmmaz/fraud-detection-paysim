"""Feature selection inside the modeling pipeline (fitted on training folds only)."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from fraud_detection.modeling import build_hist_gradient_boosting
from fraud_detection.split import RANDOM_STATE

SELECTION_METHODS = ("f_test", "forest_importance")


def build_selector(method, k, random_state=RANDOM_STATE):
    """Build a selector that keeps the k highest-ranked columns.

    Args:
        method: 'f_test' (ANOVA F-test filter) or 'forest_importance'
            (impurity importance of a small Random Forest).
        k: Number of columns to keep, at least 1.
        random_state: Seed for the forest.

    Raises:
        ValueError: If the method is unknown or k is smaller than 1.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if method == "f_test":
        return SelectKBest(score_func=f_classif, k=k)
    if method == "forest_importance":
        forest = RandomForestClassifier(
            n_estimators=30,
            max_depth=8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        )
        return SelectFromModel(forest, threshold=-np.inf, max_features=k)
    raise ValueError(f"Unknown selection method: {method}")


def build_hist_gradient_boosting_with_selection(feature_set, method, k):
    """Build the gradient boosting pipeline with a selector after preprocessing.

    The steps are 'preprocess', 'select', 'model'. Because the selector is part
    of the pipeline, cross-validation refits it on the training part of every fold.
    """
    base = build_hist_gradient_boosting(feature_set)
    steps = list(base.steps)
    steps.insert(1, ("select", build_selector(method, k)))
    return Pipeline(steps)