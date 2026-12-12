# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Bootstrap confidence intervals for test-set metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def _threshold_metrics(y_true, predicted):
    """Return precision, recall and F1 for boolean predictions."""
    tp = int(((y_true == 1) & predicted).sum())
    fp = int(((y_true == 0) & predicted).sum())
    fn = int(((y_true == 1) & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def bootstrap_confidence_intervals(
    y_true, scores, thresholds, n_boot=300, alpha=0.05, random_state=42
):
    """Estimate percentile confidence intervals by resampling test rows.

    Each bootstrap sample draws len(y_true) rows with replacement. The number
    of fraud cases therefore varies between samples, which is part of the
    uncertainty being measured. The model is not refitted.

    Args:
        y_true: True labels (0/1).
        scores: Predicted fraud scores for the same rows.
        thresholds: Dict mapping a rule name to a threshold; a row is
            predicted fraud when its score is greater than or equal to it.
        n_boot: Number of bootstrap samples.
        alpha: 1 - confidence level (0.05 gives 95% intervals).
        random_state: Seed of the random generator.

    Returns:
        A DataFrame indexed by (metric, rule) with the columns 'estimate'
        (on the full data), 'lower' and 'upper'. PR-AUC has the rule 'all'.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores)
    if len(y) != len(s):
        raise ValueError("y_true and scores must have the same length")

    rng = np.random.default_rng(random_state)
    n = len(y)
    samples = {("pr_auc", "all"): []}
    for rule in thresholds:
        for metric in ("precision", "recall", "f1"):
            samples[(metric, rule)] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, sb = y[idx], s[idx]
        samples[("pr_auc", "all")].append(average_precision_score(yb, sb))
        for rule, threshold in thresholds.items():
            values = _threshold_metrics(yb, sb >= threshold)
            for metric, value in zip(("precision", "recall", "f1"), values):
                samples[(metric, rule)].append(value)

    estimates = {("pr_auc", "all"): average_precision_score(y, s)}
    for rule, threshold in thresholds.items():
        values = _threshold_metrics(y, s >= threshold)
        for metric, value in zip(("precision", "recall", "f1"), values):
            estimates[(metric, rule)] = value

    rows = []
    for key, values in samples.items():
        lower, upper = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append({"metric": key[0], "rule": key[1],
                     "estimate": estimates[key], "lower": lower, "upper": upper})
    return pd.DataFrame(rows).set_index(["metric", "rule"])