"""PCA inside the modeling pipeline (fitted on training folds only)."""

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from fraud_detection.modeling import build_hist_gradient_boosting
from fraud_detection.preprocessing import build_preprocessor, get_feature_columns
from fraud_detection.split import RANDOM_STATE


def build_hist_gradient_boosting_with_pca(feature_set, n_components, random_state=RANDOM_STATE):
    """Build a gradient boosting pipeline with standardization and PCA before the model.

    The steps are 'preprocess', 'pca', 'model'. The preprocessing scales the
    numeric columns (PCA is sensitive to scale), so it replaces the unscaled
    preprocessing of the tree model pipeline.

    Args:
        feature_set: Feature set name (see preprocessing.FEATURE_SETS).
        n_components: Number of components (int, at least 1) or the share of
            variance to keep (float between 0 and 1).
        random_state: Seed for reproducibility.

    Raises:
        ValueError: If n_components is not positive.
    """
    if n_components <= 0:
        raise ValueError("n_components must be positive")

    numeric, categorical = get_feature_columns(feature_set)
    base = build_hist_gradient_boosting(feature_set)
    steps = list(base.steps)
    steps[0] = ("preprocess", build_preprocessor(numeric, categorical, scale=True))
    steps.insert(1, ("pca", PCA(n_components=n_components, random_state=random_state)))
    return Pipeline(steps)