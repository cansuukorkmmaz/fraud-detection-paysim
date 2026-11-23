# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the data quality module."""

import pandas as pd

from fraud_detection.quality import (
    count_duplicate_rows,
    missing_value_report,
    suspicious_value_report,
)


def test_missing_value_report_counts_and_sorts():
    df = pd.DataFrame({"a": [1, None, 3, None], "b": [1, 2, 3, 4]})
    report = missing_value_report(df)
    assert report.index[0] == "a"
    assert report.loc["a", "missing_count"] == 2
    assert report.loc["a", "missing_percent"] == 50.0
    assert report.loc["b", "missing_count"] == 0


def test_count_duplicate_rows():
    df = pd.DataFrame({"x": [1, 2, 2], "y": ["a", "b", "b"]})
    assert count_duplicate_rows(df) == 1


def test_suspicious_value_report():
    df = pd.DataFrame(
        {
            "amount": [0.0, 10_000_000.0, 50.0, 50.0],
            "oldbalanceOrg": [10.0, -5.0, 100.0, 100.0],
            "isFraud": [1, 1, 0, 0],
        }
    )
    report = suspicious_value_report(df)
    assert report["rows_with_negative_values"] == 1
    assert report["zero_amount_total"] == 1
    assert report["zero_amount_fraud"] == 1
    assert report["amount_at_cap_total"] == 1
    assert report["amount_at_cap_fraud"] == 1