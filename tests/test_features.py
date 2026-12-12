"""Tests for the engineered features."""

import pandas as pd
import pytest

from fraud_detection.features import (
    BALANCE_RELATION_FEATURES,
    TIME_FEATURES,
    add_engineered_features,
)


@pytest.fixture
def small_df():
    return pd.DataFrame(
        {
            "step": [1, 24, 25, 743],
            "amount": [100.0, 50.0, 300.0, 0.0],
            "oldbalanceOrg": [100.0, 200.0, 0.0, 0.0],
        }
    )


def test_adds_all_expected_columns(small_df):
    out = add_engineered_features(small_df)
    for column in TIME_FEATURES + BALANCE_RELATION_FEATURES:
        assert column in out.columns


def test_does_not_modify_input(small_df):
    add_engineered_features(small_df)
    assert "hour_of_day" not in small_df.columns


def test_time_features(small_df):
    out = add_engineered_features(small_df)
    assert out["hour_of_day"].tolist() == [0, 23, 0, 22]
    assert out["day"].tolist() == [0, 0, 1, 30]


def test_balance_relation_flags(small_df):
    out = add_engineered_features(small_df)
    assert out["orig_balance_is_zero"].tolist() == [0, 0, 1, 1]
    assert out["amount_exceeds_old_balance"].tolist() == [0, 0, 1, 0]
    assert out["amount_equals_old_balance"].tolist() == [1, 0, 0, 0]


def test_ratio_is_zero_when_old_balance_is_zero(small_df):
    out = add_engineered_features(small_df)
    assert out["amount_to_old_balance_ratio"].tolist() == [1.0, 0.25, 0.0, 0.0]