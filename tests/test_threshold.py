"""Tests for threshold selection and out-of-fold scores."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from fraud_detection.threshold import choose_f1_threshold, choose_threshold, out_of_fold_scores

def test_choose_threshold_on_perfectly_separated_scores():
    y = [0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.8, 0.9]
    result = choose_threshold(y, scores, min_precision=0.9)
    assert result["threshold"] == pytest.approx(0.8)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0


def test_choose_threshold_trades_recall_for_precision():
    y = [1, 1, 0, 1, 0]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    strict = choose_threshold(y, scores, min_precision=0.9)
    relaxed = choose_threshold(y, scores, min_precision=0.7)
    assert strict["threshold"] == pytest.approx(0.8)
    assert strict["recall"] == pytest.approx(2 / 3)
    assert relaxed["threshold"] == pytest.approx(0.6)
    assert relaxed["recall"] == pytest.approx(1.0)


def test_choose_threshold_raises_when_precision_is_unreachable():
    with pytest.raises(ValueError):
        choose_threshold([1, 0], [0.1, 0.9], min_precision=0.9)


def test_out_of_fold_scores_cover_every_row():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = (X["a"] > 0.5).astype(int)
    scores = out_of_fold_scores(LogisticRegression(), X, y, n_splits=4)
    assert scores.shape == (200,)
    assert ((scores >= 0) & (scores <= 1)).all()

def test_choose_f1_threshold_picks_the_balanced_point():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]
    result = choose_f1_threshold(y, scores)
    assert result["threshold"] == pytest.approx(0.35)
    assert result["f1"] == pytest.approx(0.8)