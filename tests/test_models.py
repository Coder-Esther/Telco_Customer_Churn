"""Tests for the model pipelines."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.cleaning import ALLOWED_VALUES
from src.models import (
    CATEGORIES,
    NUMBERS,
    compare_fold_by_fold,
    make_models,
    make_pipeline,
    simplify_no_service,
)


def make_features(size=200):
    """Random but valid customers."""
    rng = np.random.default_rng(0)
    data = {column: rng.choice(sorted(ALLOWED_VALUES[column]), size) for column in CATEGORIES}
    data["tenure"] = rng.integers(0, 73, size)
    data["monthly_charges"] = rng.uniform(20, 120, size)
    data["total_charges"] = data["tenure"] * data["monthly_charges"]
    return pd.DataFrame(data)


def test_no_leaky_or_repeated_columns_are_used():
    assert not {"churn", "customer_id", "total_charges"} & set(NUMBERS + CATEGORIES)


def test_no_service_becomes_no_without_changing_the_input():
    X = make_features()
    result = simplify_no_service(X)
    assert set(result["online_security"]) == {"Yes", "No"}
    assert set(result["multiple_lines"]) == {"Yes", "No"}
    assert "No internet service" in set(X["online_security"])


def test_scaler_learns_only_from_the_rows_it_is_fitted_on():
    X = make_features()
    y = pd.Series([0, 1] * 100)
    first_half = X.iloc[:100]
    pipeline = make_pipeline(LogisticRegression()).fit(first_half, y.iloc[:100])
    scaler = pipeline.named_steps["prepare"].named_transformers_["numbers"]
    assert scaler.mean_ == pytest.approx(first_half[NUMBERS].mean().to_numpy())


def test_four_models_two_with_class_weights():
    models = make_models()
    weights = [m.estimator.named_steps["model"].class_weight for m in models.values()]
    assert len(models) == 4
    assert weights.count("balanced") == 2


def test_compare_fold_by_fold_known_answer():
    results = pd.DataFrame(
        {"fold": [1, 2, 1, 2], "model": ["A", "A", "B", "B"], "pr_auc": [0.6, 0.5, 0.5, 0.75]}
    )
    assert compare_fold_by_fold(results, "A", "B").tolist() == pytest.approx([0.1, -0.25])
