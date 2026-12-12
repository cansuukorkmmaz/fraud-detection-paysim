# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Feature sets and preprocessing transformers for the fraud detection project."""

import numpy as np
from fraud_detection.features import BALANCE_RELATION_FEATURES, TIME_FEATURES
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Columns with very heavy right tails; they get a log1p transformation (Decision 8).
LOG_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "amount_to_old_balance_ratio",
]

CATEGORICAL_COLUMNS = ["type"]

# Feature sets from Decision 6.
# A: no balance columns. B: A plus the old balances (known before the transaction).
# C: all four balance columns (used to measure the leakage effect).
FEATURE_SETS = {
    "A": ["step", "amount"],
    "B": ["step", "amount", "oldbalanceOrg", "oldbalanceDest"],
    "C": [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ],
    
}
# Feature sets from Decision 13 (engineered features, see features.py).
FEATURE_SETS["A2"] = FEATURE_SETS["A"] + TIME_FEATURES
FEATURE_SETS["D"] = FEATURE_SETS["B"] + TIME_FEATURES + BALANCE_RELATION_FEATURES


def get_feature_columns(feature_set):
    """Return (numeric_columns, categorical_columns) for a feature set name.

    Args:
        feature_set: One of 'A', 'B', 'C' or 'D'.

    Raises:
        ValueError: If the feature set name is unknown.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    return list(FEATURE_SETS[feature_set]), list(CATEGORICAL_COLUMNS)


def build_preprocessor(numeric_columns, categorical_columns, scale=True):
    """Build a ColumnTransformer for the given columns.

    Args:
        numeric_columns: Names of numeric input columns.
        categorical_columns: Names of categorical input columns (one-hot encoded).
        scale: If True, apply log1p to heavy-tailed columns and standardize all
            numeric columns (for Logistic Regression). If False, numeric columns
            pass through unchanged (for tree-based models).

    Returns:
        An unfitted ColumnTransformer. It must be fitted on training data only.
    """
    log_columns = [c for c in numeric_columns if c in LOG_COLUMNS]
    plain_columns = [c for c in numeric_columns if c not in LOG_COLUMNS]

    transformers = []
    if scale:
        if log_columns:
            log_scale = Pipeline(
                [
                    ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("scale", StandardScaler()),
                ]
            )
            transformers.append(("log_scale", log_scale, log_columns))
        if plain_columns:
            transformers.append(("scale", StandardScaler(), plain_columns))
    else:
        transformers.append(("numeric", "passthrough", list(numeric_columns)))

    transformers.append(
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            list(categorical_columns),
        )
    )
    return ColumnTransformer(transformers, verbose_feature_names_out=False)