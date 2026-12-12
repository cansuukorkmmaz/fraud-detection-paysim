# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the preprocessing module."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.preprocessing import (
    FEATURE_SETS,
    build_preprocessor,
    get_feature_columns,
)


def make_df():
    df = pd.DataFrame(
        {
            "step": [1, 2, 3, 4, 5],
            "type": pd.Categorical(["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]),
            "amount": [10.0, 100.0, 1000.0, 10000.0, 100000.0],
        }
    )
    return df


def test_feature_set_a_has_no_balance_columns():
    numeric, _ = get_feature_columns("A")
    assert not any("balance" in col for col in numeric)


def test_feature_set_b_has_only_old_balances():
    numeric, _ = get_feature_columns("B")
    balance_cols = [col for col in numeric if "balance" in col]
    assert all(col.startswith("old") for col in balance_cols)
    assert len(balance_cols) == 2


def test_feature_set_c_contains_all_balance_columns():
    numeric, _ = get_feature_columns("C")
    assert len([col for col in numeric if "balance" in col]) == 4
    assert set(FEATURE_SETS["B"]).issubset(set(numeric))


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError):
        get_feature_columns("Z")


def test_scaled_numeric_columns_have_zero_mean_and_unit_std():
    df = make_df()
    pre = build_preprocessor(["step", "amount"], ["type"], scale=True)
    out = pd.DataFrame(pre.fit_transform(df), columns=pre.get_feature_names_out())
    assert out["amount"].mean() == pytest.approx(0.0, abs=1e-9)
    assert out["amount"].std(ddof=0) == pytest.approx(1.0)
    assert out["step"].mean() == pytest.approx(0.0, abs=1e-9)


def test_one_hot_creates_one_column_per_type():
    df = make_df()
    pre = build_preprocessor(["step", "amount"], ["type"], scale=True)
    out = pd.DataFrame(pre.fit_transform(df), columns=pre.get_feature_names_out())
    type_cols = [col for col in out.columns if col.startswith("type_")]
    assert len(type_cols) == 5
    assert (out[type_cols].sum(axis=1) == 1).all()


def test_no_scaling_keeps_raw_values():
    df = make_df()
    pre = build_preprocessor(["step", "amount"], ["type"], scale=False)
    out = pd.DataFrame(pre.fit_transform(df), columns=pre.get_feature_names_out())
    assert list(out["amount"]) == list(df["amount"])
    assert list(out["step"]) == list(df["step"])


def test_unseen_category_does_not_raise():
    train = make_df()
    test = pd.DataFrame({"step": [6], "type": ["UNKNOWN_TYPE"], "amount": [50.0]})
    pre = build_preprocessor(["step", "amount"], ["type"], scale=True)
    pre.fit(train)
    out = pd.DataFrame(pre.transform(test), columns=pre.get_feature_names_out())
    type_cols = [col for col in out.columns if col.startswith("type_")]
    assert (out[type_cols].sum(axis=1) == 0).all()


def test_scaler_is_fitted_on_training_data_only():
    train = make_df()
    test = pd.DataFrame({"step": [100], "type": ["PAYMENT"], "amount": [10.0]})
    pre = build_preprocessor(["step", "amount"], ["type"], scale=True)
    pre.fit(train)
    out = pd.DataFrame(pre.transform(test), columns=pre.get_feature_names_out())
    train_step = train["step"]
    expected = (100 - train_step.mean()) / train_step.std(ddof=0)
    assert out["step"].iloc[0] == pytest.approx(expected)


def test_engineered_feature_sets_contain_expected_columns():
    from fraud_detection.features import BALANCE_RELATION_FEATURES, TIME_FEATURES
    from fraud_detection.preprocessing import get_feature_columns

    numeric_a2, _ = get_feature_columns("A2")
    numeric_d, _ = get_feature_columns("D")
    assert numeric_a2 == ["step", "amount"] + TIME_FEATURES
    assert set(BALANCE_RELATION_FEATURES) <= set(numeric_d)
    assert "oldbalanceOrg" in numeric_d
    assert "newbalanceOrig" not in numeric_d
    assert "newbalanceDest" not in numeric_d