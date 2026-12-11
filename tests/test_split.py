# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the train/test split module."""

import pandas as pd
import pytest

from fraud_detection.split import make_train_test_split


def make_df(n_rows=1000, n_fraud=20):
    df = pd.DataFrame({"x": range(n_rows), "isFraud": 0})
    df.loc[: n_fraud - 1, "isFraud"] = 1
    return df


def test_split_sizes():
    train_df, test_df = make_train_test_split(make_df())
    assert len(train_df) == 800
    assert len(test_df) == 200


def test_split_keeps_fraud_rate():
    train_df, test_df = make_train_test_split(make_df())
    assert train_df["isFraud"].sum() == 16
    assert test_df["isFraud"].sum() == 4


def test_split_has_no_overlap_and_loses_no_rows():
    df = make_df()
    train_df, test_df = make_train_test_split(df)
    assert set(train_df.index).isdisjoint(set(test_df.index))
    assert set(train_df.index) | set(test_df.index) == set(df.index)


def test_split_is_reproducible():
    df = make_df()
    train_a, _ = make_train_test_split(df)
    train_b, _ = make_train_test_split(df)
    assert list(train_a.index) == list(train_b.index)


def test_different_seed_gives_different_split():
    df = make_df()
    train_a, _ = make_train_test_split(df, random_state=1)
    train_b, _ = make_train_test_split(df, random_state=2)
    assert list(train_a.index) != list(train_b.index)


def test_missing_target_raises():
    with pytest.raises(KeyError):
        make_train_test_split(make_df().drop(columns=["isFraud"]))