# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the modeling module."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.modeling import (
    build_hist_gradient_boosting,
    build_logistic_regression,
    build_random_forest,
    cross_validate_model,
)

TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]


def make_data(n_rows=600, fraud_rate=0.1, seed=0):
    rng = np.random.default_rng(seed)
    y = pd.Series((rng.random(n_rows) < fraud_rate).astype(int), name="isFraud")
    amount = np.where(y == 1, rng.lognormal(12, 0.5, n_rows), rng.lognormal(8, 0.5, n_rows))
    X = pd.DataFrame(
        {
            "step": rng.integers(1, 744, n_rows),
            "type": pd.Categorical(rng.choice(TYPES, n_rows), categories=TYPES),
            "amount": amount,
        }
    )
    return X, y


def test_pipeline_has_preprocess_and_model_steps():
    model = build_logistic_regression("A")
    assert [name for name, _ in model.steps] == ["preprocess", "model"]


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError):
        build_logistic_regression("Z")


def test_cross_validation_returns_one_row_per_fold():
    X, y = make_data()
    results = cross_validate_model(build_logistic_regression("A"), X, y, n_splits=3)
    assert len(results) == 3
    for column in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        assert column in results.columns


def test_cross_validation_beats_chance_on_separable_data():
    X, y = make_data()
    results = cross_validate_model(build_logistic_regression("A"), X, y, n_splits=3)
    assert results["roc_auc"].min() > 0.9
    assert results["pr_auc"].min() > 0.5


def test_cross_validation_is_reproducible():
    X, y = make_data()
    first = cross_validate_model(build_logistic_regression("A"), X, y, n_splits=3)
    second = cross_validate_model(build_logistic_regression("A"), X, y, n_splits=3)
    pd.testing.assert_frame_equal(first, second)


def test_every_validation_fold_contains_fraud():
    X, y = make_data()
    results = cross_validate_model(build_logistic_regression("A"), X, y, n_splits=3)
    assert ((results["tp"] + results["fn"]) > 0).all()

def test_gradient_boosting_pipeline_has_preprocess_and_model_steps():
    model = build_hist_gradient_boosting("A")
    assert [name for name, _ in model.steps] == ["preprocess", "model"]


def test_gradient_boosting_does_not_scale_numeric_columns():
    X, y = make_data()
    model = build_hist_gradient_boosting("A")
    model.fit(X, y)
    transformed = model.named_steps["preprocess"].transform(X)
    names = list(model.named_steps["preprocess"].get_feature_names_out())
    assert list(transformed[:, names.index("amount")]) == list(X["amount"])


def test_gradient_boosting_cross_validation_beats_chance():
    X, y = make_data()
    results = cross_validate_model(build_hist_gradient_boosting("A"), X, y, n_splits=3)
    assert results["roc_auc"].min() > 0.9
    assert results["pr_auc"].min() > 0.5


def test_random_forest_pipeline_has_preprocess_and_model_steps():
    model = build_random_forest("A", n_estimators=5)
    assert [name for name, _ in model.steps] == ["preprocess", "model"]


def test_random_forest_uses_requested_number_of_trees():
    model = build_random_forest("A", n_estimators=7)
    assert model.named_steps["model"].n_estimators == 7


def test_random_forest_cross_validation_beats_chance():
    X, y = make_data()
    results = cross_validate_model(build_random_forest("A", n_estimators=20), X, y, n_splits=3)
    assert results["roc_auc"].min() > 0.9
    assert results["pr_auc"].min() > 0.5