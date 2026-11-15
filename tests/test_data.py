# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the data loading module."""

import pytest

from fraud_detection.data import EXPECTED_COLUMNS, load_raw_data

HEADER = (
    "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,"
    "nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud\n"
)
ROWS = (
    "1,PAYMENT,100.5,C1,500.0,399.5,M1,0.0,0.0,0,0\n"
    "2,TRANSFER,900.0,C2,900.0,0.0,C3,10.0,910.0,1,0\n"
)


@pytest.fixture
def sample_csv(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text(HEADER + ROWS)
    return path


def test_load_returns_expected_columns(sample_csv):
    df = load_raw_data(sample_csv)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_load_uses_compact_dtypes(sample_csv):
    df = load_raw_data(sample_csv)
    assert str(df["step"].dtype) == "int16"
    assert str(df["isFraud"].dtype) == "int8"
    assert str(df["type"].dtype) == "category"


def test_nrows_limits_rows(sample_csv):
    df = load_raw_data(sample_csv, nrows=1)
    assert len(df) == 1


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("step,type\n1,PAYMENT\n")
    with pytest.raises(ValueError):
        load_raw_data(path)