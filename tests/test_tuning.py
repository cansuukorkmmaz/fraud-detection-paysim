# AI usage: Claude (Anthropic) drafted these tests. The author reviewed them.
"""Tests for the tuning module."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid, ParameterSampler
from fraud_detection.modeling import (
    build_hist_gradient_boosting,
    build_logistic_regression,
    build_random_forest,
)
from fraud_detection.tuning import (
    HGB_SENSITIVITY_GRID,
    HGB_COMBINED_GRID,
    SEARCH_SPACES,
    run_grid_search,
    run_random_search,
    search_results_table,
)
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]


def test_hgb_combined_grid_has_two_valid_configurations():
    configurations = list(ParameterGrid(HGB_COMBINED_GRID))
    assert len(configurations) == 2
    for params in configurations:
        build_hist_gradient_boosting("A").set_params(**params)


def make_data(n_rows=600, fraud_rate=0.1, seed=0):
    rng = np.random.default_rng(seed)
    y = pd.Series((rng.random(n_rows) < fraud_rate).astype(int), name="isFraud")
    amount = np.where(y == 1, rng.lognormal(12, 0.5, n_rows), rng.lognormal(8, 0.5, n_rows))
    X = pd.DataFrame(
        {
            "step": rng.integers(1, 744, n_rows),
            "type": pd.Categorical(rng.choice(TYPES, n_rows), categories=TYPES),
            "amount": amount,
        }
    )
    return X, y


BUILDERS = {
    "logistic_regression": build_logistic_regression,
    "hist_gradient_boosting": build_hist_gradient_boosting,
    "random_forest": build_random_forest,
}


@pytest.mark.parametrize("name", list(SEARCH_SPACES))
def test_search_space_parameter_names_are_valid(name):
    model = BUILDERS[name]("A")
    sample = list(ParameterSampler(SEARCH_SPACES[name], n_iter=3, random_state=0))
    for params in sample:
        model.set_params(**params)


def test_random_search_returns_requested_number_of_candidates():
    X, y = make_data()
    search = run_random_search(
        build_logistic_regression("A"),
        SEARCH_SPACES["logistic_regression"],
        X,
        y,
        n_iter=3,
        n_splits=3,
    )
    table = search_results_table(search)
    assert len(table) == 3
    assert list(table["rank"]) == sorted(table["rank"])
    assert table["pr_auc_mean"].between(0, 1).all()
    assert "C" in table.columns


def test_random_search_is_reproducible():
    X, y = make_data()
    kwargs = dict(n_iter=3, n_splits=3)
    first = run_random_search(
        build_logistic_regression("A"), SEARCH_SPACES["logistic_regression"], X, y, **kwargs
    )
    second = run_random_search(
        build_logistic_regression("A"), SEARCH_SPACES["logistic_regression"], X, y, **kwargs
    )
    assert first.best_params_ == second.best_params_


def test_hgb_sensitivity_grid_parameter_names_are_valid_and_includes_default():
    model = build_hist_gradient_boosting("A")
    candidates = list(ParameterGrid(HGB_SENSITIVITY_GRID))
    assert {} in candidates
    for params in candidates:
        model.set_params(**params)


def test_grid_search_table_labels_none_and_default():
    X, y = make_data()
    grid = [{}, {"model__class_weight": [None]}]
    search = run_grid_search(build_logistic_regression("A"), grid, X, y, n_splits=3)
    table = search_results_table(search)
    assert len(table) == 2
    assert set(table["class_weight"]) == {"default", "None"}