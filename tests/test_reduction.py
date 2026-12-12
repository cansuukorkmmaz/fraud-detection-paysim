"""Tests for the PCA pipeline."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.reduction import build_hist_gradient_boosting_with_pca


def make_small_data():
    rng = np.random.default_rng(0)
    n = 300
    amount = rng.uniform(1, 1000, n)
    df = pd.DataFrame(
        {
            "step": rng.integers(1, 744, n),
            "amount": amount,
            "type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"], n),
        }
    )
    y = (amount > 800).astype(int)
    return df, y


def test_pipeline_step_order():
    pipe = build_hist_gradient_boosting_with_pca("A", 2)
    assert [name for name, _ in pipe.steps] == ["preprocess", "pca", "model"]


def test_pipeline_fits_and_keeps_requested_components():
    df, y = make_small_data()
    pipe = build_hist_gradient_boosting_with_pca("A", 2)
    pipe.fit(df, y)
    assert pipe.named_steps["pca"].n_components_ == 2
    assert pipe.predict_proba(df).shape == (len(df), 2)


def test_variance_share_is_accepted():
    df, y = make_small_data()
    pipe = build_hist_gradient_boosting_with_pca("A", 0.95)
    pipe.fit(df, y)
    assert pipe.named_steps["pca"].n_components_ >= 1


def test_non_positive_components_raise():
    with pytest.raises(ValueError):
        build_hist_gradient_boosting_with_pca("A", 0)