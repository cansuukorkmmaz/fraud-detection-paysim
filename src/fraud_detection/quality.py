# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Data quality checks: missing values, duplicates, and suspicious values."""

import pandas as pd

# Largest fraud amount observed in the raw data; checked as a possible simulator limit.
AMOUNT_CAP = 10_000_000.0


def missing_value_report(df):
    """Return missing value counts and percentages for every column.

    Args:
        df: Input DataFrame.

    Returns:
        A DataFrame indexed by column name with the columns 'missing_count'
        and 'missing_percent', sorted from most to least missing.
    """
    counts = df.isna().sum()
    report = pd.DataFrame(
        {
            "missing_count": counts,
            "missing_percent": counts / len(df) * 100,
        }
    )
    return report.sort_values("missing_count", ascending=False)


def count_duplicate_rows(df):
    """Count rows that exactly repeat an earlier row across all columns."""
    return int(df.duplicated().sum())


def suspicious_value_report(df, amount_cap=AMOUNT_CAP):
    """Count values that may be recording errors or simulator limits.

    Requires the columns 'amount' and 'isFraud'.

    Args:
        df: Input DataFrame.
        amount_cap: Amount value to check as a possible upper limit.

    Returns:
        A dict mapping each check name to the number of matching rows.
    """
    is_fraud = df["isFraud"] == 1
    numeric = df.select_dtypes(include="number")
    zero_amount = df["amount"] == 0
    at_cap = df["amount"] == amount_cap

    return {
        "rows_with_negative_values": int((numeric < 0).any(axis=1).sum()),
        "zero_amount_total": int(zero_amount.sum()),
        "zero_amount_fraud": int((zero_amount & is_fraud).sum()),
        "amount_at_cap_total": int(at_cap.sum()),
        "amount_at_cap_fraud": int((at_cap & is_fraud).sum()),
    }