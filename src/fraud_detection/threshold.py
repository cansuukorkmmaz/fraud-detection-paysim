"""Out-of-fold scores and classification threshold selection (training data only)."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_recall_curve

from fraud_detection.split import RANDOM_STATE


def out_of_fold_scores(model, X, y, n_splits=5, random_state=RANDOM_STATE):
    """Return a fraud score for every row, each produced by a model that did not see that row.

    Uses the same kind of stratified shuffled folds as cross-validation. Use this
    on the training set only, never on the test set.

    Args:
        model: Estimator with predict_proba (it is cloned for every fold).
        X: Feature DataFrame.
        y: Binary labels.
        n_splits: Number of folds.
        random_state: Seed of the fold split.

    Returns:
        A 1-D array with the predicted probability of class 1 for every row.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    return proba[:, 1]


def choose_threshold(y_true, y_score, min_precision=0.9):
    """Choose the threshold with the highest recall among those with precision >= min_precision.

    Among thresholds with equal recall the largest threshold is returned (fewer alerts).

    Args:
        y_true: Binary labels.
        y_score: Scores for class 1.
        min_precision: Smallest acceptable precision, between 0 and 1.

    Returns:
        A dict with 'threshold', 'precision' and 'recall' at the chosen threshold.

    Raises:
        ValueError: If no threshold reaches min_precision.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]
    acceptable = np.flatnonzero(precision >= min_precision)
    if len(acceptable) == 0:
        raise ValueError(f"No threshold reaches precision {min_precision}")
    best_recall = recall[acceptable].max()
    candidates = acceptable[recall[acceptable] == best_recall]
    chosen = candidates[np.argmax(thresholds[candidates])]
    return {
        "threshold": float(thresholds[chosen]),
        "precision": float(precision[chosen]),
        "recall": float(recall[chosen]),
    }

def choose_f1_threshold(y_true, y_score):
    """Choose the threshold that maximizes F1 (largest threshold among ties).

    Args:
        y_true: Binary labels.
        y_score: Scores for class 1.

    Returns:
        A dict with 'threshold', 'precision', 'recall' and 'f1' at the chosen threshold.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    best = np.flatnonzero(f1 == f1.max())
    chosen = best[np.argmax(thresholds[best])]
    return {
        "threshold": float(thresholds[chosen]),
        "precision": float(precision[chosen]),
        "recall": float(recall[chosen]),
        "f1": float(f1[chosen]),
    }