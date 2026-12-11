# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Evaluation metrics for the fraud detection project."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


def evaluate_predictions(y_true, y_score, threshold=DEFAULT_THRESHOLD):
    """Compute classification metrics from true labels and fraud scores.

    A row is predicted as fraud when its score is greater than or equal to the
    threshold. Precision, recall, F1, and the confusion matrix depend on the
    threshold. ROC-AUC and PR-AUC use the scores directly and do not.

    Args:
        y_true: True labels (0 = legitimate, 1 = fraud).
        y_score: Fraud scores or probabilities, one per row.
        threshold: Decision threshold for turning scores into predictions.

    Returns:
        A dict with the keys: threshold, tp, fp, fn, tn, precision, recall, f1,
        accuracy, roc_auc, pr_auc. Precision is 0 when no row is predicted as
        fraud. PR-AUC is the average precision score.

    Raises:
        ValueError: If y_true contains only one class (AUC is undefined).
    """
    if np.unique(y_true).size < 2:
        raise ValueError("y_true must contain both classes to compute AUC metrics.")

    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }