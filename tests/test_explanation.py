"""Tests for the model explanations and group checks."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.explanation import (
    FEATURE_GROUPS,
    compare_groups,
    explain_customers,
    find_group,
    group_importance,
    pick_example_customers,
)
from src.models import CATEGORIES, NUMBERS, make_pipeline
from tests.test_models import make_features


@pytest.fixture
def fitted():
    """A model fitted on random customers whose churn depends only on contract."""
    X = make_features(400)
    y = X["contract"].eq("Month-to-month").astype(int)
    return make_pipeline(LogisticRegression()).fit(X, y), X, y


def test_every_model_input_is_in_exactly_one_group():
    grouped = [column for columns in FEATURE_GROUPS.values() for column in columns]
    assert sorted(grouped) == sorted(NUMBERS + CATEGORIES)


def test_find_group_for_encoded_columns():
    assert find_group("contract_Two year") == "Contract"
    assert find_group("monthly_charges") == "Services and charges"


def test_effects_add_up_to_the_predicted_risk(fitted):
    model, X, _ = fitted
    effects, start = explain_customers(model, X, X)
    risk = 1 / (1 + np.exp(-(start + effects.sum(axis=1))))
    assert risk.to_numpy() == pytest.approx(model.predict_proba(X)[:, 1])


def test_importance_finds_the_only_useful_group(fitted):
    model, X, y = fitted
    drops = group_importance(model, X, y, n_shuffles=2).groupby("group")["drop"].mean()
    assert drops.idxmax() == "Contract"


def make_predictions():
    return pd.DataFrame(
        {
            "customer_id": list("abcd"),
            "churn": ["Yes", "Yes", "No", "No"],
            "risk": [0.9, 0.1, 0.8, 0.2],
            "senior_citizen": ["Yes", "No", "Yes", "No"],
        }
    )


def test_example_customers_known_answer():
    assert pick_example_customers(make_predictions()).tolist() == ["a", "c", "b"]


def test_compare_groups_known_answer():
    result = compare_groups(make_predictions(), "senior_citizen", share=0.5)
    assert result.loc["Yes", "share_contacted"] == 1
    assert result.loc["Yes", "precision_on_list"] == 0.5
    assert result.loc["No", "churners_reached"] == 0
