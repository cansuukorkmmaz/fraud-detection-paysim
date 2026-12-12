# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the bootstrap module."""

import numpy as np
import pytest

from fraud_detection.bootstrap import bootstrap_confidence_intervals


def make_data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    scores = np.where(y == 1, rng.beta(5, 2, n), rng.beta(2, 5, n))
    return y, scores


def test_output_shape_and_order():
    y, s = make_data()
    result = bootstrap_confidence_intervals(y, s, {"rule": 0.5}, n_boot=50)
    assert ("pr_auc", "all") in result.index
    assert ("recall", "rule") in result.index
    assert (result["lower"] <= result["upper"]).all()


def test_estimate_is_inside_interval_for_stable_metric():
    y, s = make_data()
    result = bootstrap_confidence_intervals(y, s, {"rule": 0.5}, n_boot=200)
    row = result.loc[("pr_auc", "all")]
    assert row["lower"] <= row["estimate"] <= row["upper"]


def test_same_seed_gives_same_result():
    y, s = make_data()
    a = bootstrap_confidence_intervals(y, s, {"rule": 0.5}, n_boot=30, random_state=1)
    b = bootstrap_confidence_intervals(y, s, {"rule": 0.5}, n_boot=30, random_state=1)
    assert a.equals(b)


def test_perfect_scores_give_degenerate_interval():
    y = np.array([0, 0, 0, 1, 1] * 100)
    s = y.astype(float)
    result = bootstrap_confidence_intervals(y, s, {"rule": 0.5}, n_boot=30)
    assert result.loc[("precision", "rule"), "lower"] == 1.0
    assert result.loc[("recall", "rule"), "upper"] == 1.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        bootstrap_confidence_intervals([0, 1], [0.1], {"r": 0.5})