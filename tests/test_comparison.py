"""Tests for the paired comparison module."""

import pytest

from fraud_detection.comparison import paired_comparison

BEFORE = [0.30, 0.31, 0.29, 0.32, 0.30]
AFTER = [0.35, 0.37, 0.33, 0.37, 0.37]


def test_paired_comparison_reports_improvement():
    result = paired_comparison(BEFORE, AFTER)
    assert result["n_pairs"] == 5
    assert result["n_improved"] == 5
    assert result["mean_diff"] == pytest.approx(0.054)
    assert result["t_pvalue"] < 0.01


def test_wilcoxon_p_value_cannot_go_below_exact_minimum_with_five_pairs():
    result = paired_comparison(BEFORE, AFTER)
    assert result["wilcoxon_pvalue"] == pytest.approx(0.0625)


def test_identical_scores_give_p_value_one():
    result = paired_comparison(BEFORE, BEFORE)
    assert result["mean_diff"] == 0.0
    assert result["t_pvalue"] == 1.0
    assert result["wilcoxon_pvalue"] == 1.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        paired_comparison([0.1, 0.2], [0.1, 0.2, 0.3])


def test_single_pair_raises():
    with pytest.raises(ValueError):
        paired_comparison([0.1], [0.2])