"""Tests for the feature selection pipeline."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.selection import (
    SELECTION_METHODS,
    build_hist_gradient_boosting_with_selection,
    build_selector,
)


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
    pipe = build_hist_gradient_boosting_with_selection("A", "f_test", 2)
    assert [name for name, _ in pipe.steps] == ["preprocess", "select", "model"]


@pytest.mark.parametrize("method", SELECTION_METHODS)
def test_pipeline_fits_and_keeps_k_columns(method):
    df, y = make_small_data()
    pipe = build_hist_gradient_boosting_with_selection("A", method, 3)
    pipe.fit(df, y)
    assert pipe.named_steps["select"].get_support().sum() == 3
    assert pipe.predict_proba(df).shape == (len(df), 2)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        build_selector("not_a_method", 3)


def test_invalid_k_raises():
    with pytest.raises(ValueError):
        build_selector("f_test", 0)