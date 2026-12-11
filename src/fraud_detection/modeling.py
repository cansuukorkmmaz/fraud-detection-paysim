# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Model construction and cross-validation for the fraud detection project."""

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from fraud_detection.evaluation import DEFAULT_THRESHOLD, evaluate_predictions
from fraud_detection.preprocessing import build_preprocessor, get_feature_columns
from fraud_detection.split import RANDOM_STATE


def build_logistic_regression(feature_set="A", class_weight="balanced", random_state=RANDOM_STATE):
    """Build a Logistic Regression pipeline: preprocessing followed by the model.

    Args:
        feature_set: Feature set name ('A', 'B', or 'C', see Decision 6).
        class_weight: Passed to LogisticRegression. 'balanced' gives the rare
            fraud class a larger weight; None gives all rows the same weight.
        random_state: Seed for reproducibility.

    Returns:
        An unfitted scikit-learn Pipeline with the steps 'preprocess' and 'model'.
        The input DataFrame must contain the columns of the chosen feature set.
    """
    numeric, categorical = get_feature_columns(feature_set)
    preprocessor = build_preprocessor(numeric, categorical, scale=True)
    classifier = LogisticRegression(
        class_weight=class_weight,
        max_iter=1000,
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocessor), ("model", classifier)])


def build_hist_gradient_boosting(feature_set="A", class_weight="balanced", random_state=RANDOM_STATE):
    """Build a gradient boosting pipeline: preprocessing followed by the model.

    Tree-based models are not sensitive to feature scaling, so numeric columns
    pass through unchanged and only the type column is one-hot encoded.
    Hyperparameters are the scikit-learn defaults (the "before tuning" setting).

    Args:
        feature_set: Feature set name ('A', 'B', or 'C', see Decision 6).
        class_weight: Passed to HistGradientBoostingClassifier.
        random_state: Seed for reproducibility.

    Returns:
        An unfitted scikit-learn Pipeline with the steps 'preprocess' and 'model'.
    """
    numeric, categorical = get_feature_columns(feature_set)
    preprocessor = build_preprocessor(numeric, categorical, scale=False)
    classifier = HistGradientBoostingClassifier(
        class_weight=class_weight,
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocessor), ("model", classifier)])


def build_random_forest(
    feature_set="A",
    n_estimators=100,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
):
    """Build a Random Forest pipeline: preprocessing followed by the model.

    Numeric columns pass through unchanged (trees do not need scaling) and the
    type column is one-hot encoded. Other hyperparameters are the scikit-learn
    defaults (the "before tuning" setting).

    Args:
        feature_set: Feature set name ('A', 'B', or 'C', see Decision 6).
        n_estimators: Number of trees.
        class_weight: Passed to RandomForestClassifier.
        random_state: Seed for reproducibility.
        n_jobs: Number of CPU cores to use (-1 means all cores).

    Returns:
        An unfitted scikit-learn Pipeline with the steps 'preprocess' and 'model'.
    """
    numeric, categorical = get_feature_columns(feature_set)
    preprocessor = build_preprocessor(numeric, categorical, scale=False)
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight=class_weight,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocessor), ("model", classifier)])



def cross_validate_model(
    model,
    X,
    y,
    n_splits=5,
    random_state=RANDOM_STATE,
    threshold=DEFAULT_THRESHOLD,
):
    """Run stratified cross-validation and return the metrics of every fold.

    In each fold a fresh copy of the model is fitted on the training part only
    (including all preprocessing steps inside the pipeline) and evaluated on the
    held-out part. Use this on the training set only, never on the test set.

    Args:
        model: An unfitted scikit-learn estimator or Pipeline with predict_proba.
        X: Input DataFrame.
        y: Target Series (0 = legitimate, 1 = fraud), aligned with X.
        n_splits: Number of folds.
        random_state: Seed for shuffling the folds.
        threshold: Threshold for the threshold-dependent metrics.

    Returns:
        A DataFrame with one row per fold (index 'fold') and the columns returned
        by evaluate_predictions.
    """
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        scores = fold_model.predict_proba(X.iloc[valid_idx])[:, 1]
        metrics = evaluate_predictions(y.iloc[valid_idx], scores, threshold)
        metrics["fold"] = fold
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("fold")