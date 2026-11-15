# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Data loading utilities for the PaySim fraud detection dataset."""

from pathlib import Path

import pandas as pd

# Project root is two levels above src/fraud_detection/data.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"

EXPECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

# Compact dtypes reduce memory use. Amounts and balances stay float64 to keep precision.
DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def load_raw_data(path=DEFAULT_RAW_PATH, nrows=None):
    """Load the raw PaySim CSV file with explicit dtypes.

    Args:
        path: Path to the CSV file.
        nrows: Optional number of rows to read (useful for quick tests).

    Returns:
        A DataFrame with all expected columns.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If any expected column is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")

    df = pd.read_csv(path, dtype=DTYPES, nrows=nrows)

    missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    return df