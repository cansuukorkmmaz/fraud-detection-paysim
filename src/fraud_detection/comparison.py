"""Paired statistical comparison of two sets of cross-validation scores."""

import numpy as np
from scipy import stats


def paired_comparison(before, after):
    """Compare per-fold scores of two configurations evaluated on the same folds.

    Args:
        before: 1-D sequence of scores of the reference configuration.
        after: 1-D sequence of scores of the new configuration, same folds and order.

    Returns:
        A dict with the means, the mean and standard deviation of the paired
        differences (after minus before), the paired t-test and the Wilcoxon
        signed-rank test (two-sided), and the number of folds that improved.

    Raises:
        ValueError: If the inputs are not 1-D, differ in length, or have fewer than two pairs.
    """
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if before.ndim != 1 or before.shape != after.shape:
        raise ValueError("before and after must be 1-D arrays of the same length")
    if len(before) < 2:
        raise ValueError("at least two pairs are needed")

    diff = after - before
    if np.allclose(diff, 0):
        t_stat, t_p, w_stat, w_p = 0.0, 1.0, 0.0, 1.0
    else:
        t_stat, t_p = stats.ttest_rel(after, before)
        w_stat, w_p = stats.wilcoxon(after, before)

    return {
        "n_pairs": int(len(diff)),
        "mean_before": float(before.mean()),
        "mean_after": float(after.mean()),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)),
        "n_improved": int((diff > 0).sum()),
        "t_statistic": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_statistic": float(w_stat),
        "wilcoxon_pvalue": float(w_p),
    }