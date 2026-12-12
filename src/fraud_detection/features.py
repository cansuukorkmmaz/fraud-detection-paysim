"""Engineered features that use only information known before a transaction completes."""

import numpy as np

HOURS_PER_DAY = 24

TIME_FEATURES = ["hour_of_day", "day"]
BALANCE_RELATION_FEATURES = [
    "orig_balance_is_zero",
    "amount_exceeds_old_balance",
    "amount_equals_old_balance",
    "amount_to_old_balance_ratio",
]


def add_engineered_features(df):
    """Return a copy of df with time and balance relation features added.

    Requires the columns 'step', 'amount' and 'oldbalanceOrg'. Post-transaction
    balances are never used, so no feature depends on the transaction outcome.

    Args:
        df: Input DataFrame.

    Returns:
        A new DataFrame with the columns in TIME_FEATURES and BALANCE_RELATION_FEATURES.
    """
    out = df.copy()
    step = out["step"].astype("int32")
    amount = out["amount"]
    old_balance = out["oldbalanceOrg"]

    out["hour_of_day"] = ((step - 1) % HOURS_PER_DAY).astype("int8")
    out["day"] = ((step - 1) // HOURS_PER_DAY).astype("int8")

    out["orig_balance_is_zero"] = (old_balance == 0).astype("int8")
    out["amount_exceeds_old_balance"] = (amount > old_balance).astype("int8")
    out["amount_equals_old_balance"] = ((amount == old_balance) & (amount > 0)).astype("int8")
    ratio = np.divide(amount, old_balance, out=np.zeros(len(out)), where=old_balance > 0)
    out["amount_to_old_balance_ratio"] = ratio
    return out