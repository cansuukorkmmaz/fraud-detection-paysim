# AI usage: Claude (Anthropic) drafted this module. The author reviewed and tested it.
"""Train/test split utilities for the fraud detection project."""

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "isFraud"


def make_train_test_split(df, target=TARGET, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Split a DataFrame into train and test sets, keeping the fraud rate equal.

    Args:
        df: Input DataFrame that contains the target column.
        target: Name of the binary target column.
        test_size: Fraction of rows that go to the test set.
        random_state: Seed that makes the split reproducible.

    Returns:
        A tuple (train_df, test_df). The original row labels (index) are kept,
        so every row can be traced back to the input DataFrame.

    Raises:
        KeyError: If the target column is missing.
    """
    if target not in df.columns:
        raise KeyError(f"Target column not found: {target}")

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target],
    )
    return train_df, test_df