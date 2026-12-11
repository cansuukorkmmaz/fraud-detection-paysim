# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the evaluation module."""

import numpy as np
import pytest

from fraud_detection.evaluation import evaluate_predictions


def test_perfect_scores_give_perfect_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    result = evaluate_predictions(y_true, y_score)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["pr_auc"] == 1.0


def test_confusion_matrix_counts_and_metrics():
    y_true = np.array([1, 1, 0, 0, 0])
    y_score = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    result = evaluate_predictions(y_true, y_score, threshold=0.5)
    assert (result["tp"], result["fn"], result["fp"], result["tn"]) == (1, 1, 1, 2)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["accuracy"] == pytest.approx(0.6)


def test_always_normal_model_has_high_accuracy_but_zero_recall():
    y_true = np.array([1] + [0] * 99)
    y_score = np.zeros(100)
    result = evaluate_predictions(y_true, y_score)
    assert result["accuracy"] == pytest.approx(0.99)
    assert result["recall"] == 0.0
    assert result["precision"] == 0.0


def test_constant_scores_give_chance_level_auc():
    y_true = np.array([1] + [0] * 9)
    y_score = np.full(10, 0.5)
    result = evaluate_predictions(y_true, y_score, threshold=0.5)
    assert result["roc_auc"] == pytest.approx(0.5)
    assert result["pr_auc"] == pytest.approx(0.1)


def test_higher_threshold_reduces_predicted_fraud():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    result = evaluate_predictions(y_true, y_score, threshold=0.95)
    assert result["tp"] == 0
    assert result["fn"] == 2
    assert result["roc_auc"] == 1.0


def test_single_class_labels_raise():
    with pytest.raises(ValueError):
        evaluate_predictions(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))