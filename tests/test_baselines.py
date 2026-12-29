"""Tests for the metrics and the simple rule, using made-up customers."""

import numpy as np
import pandas as pd
import pytest

from src.baselines import NewestMonthlyFirst, split_features_target
from src.evaluation import churners_in_top, cross_validate_model, score_predictions


def test_top_customers_known_answer():
    # The two highest scores are one churner and one who stayed.
    contacted, churners = churners_in_top([1, 0, 1, 0], [0.9, 0.8, 0.3, 0.1], share=0.5)
    assert (contacted, churners) == (2, 1)


def test_tied_scores_use_the_average_result():
    # Everyone is tied and half churned, so 2 random picks find 1 churner on average.
    contacted, churners = churners_in_top([1, 1, 0, 0], [0.5] * 4, share=0.5)
    assert (contacted, churners) == (2, 1)


def test_tied_result_does_not_depend_on_row_order():
    scores = [0.5] * 10
    first = churners_in_top([1] * 3 + [0] * 7, scores, share=0.2)
    second = churners_in_top([0] * 7 + [1] * 3, scores, share=0.2)
    assert first == pytest.approx(second)


def test_perfect_ranking_scores_one():
    y = [1] * 10 + [0] * 90
    result = score_predictions(y, np.arange(100, 0, -1))
    assert result == pytest.approx(
        {"pr_auc": 1, "roc_auc": 1, "precision_top10": 1, "recall_top10": 1}
    )


def make_customers():
    """Short-tenure monthly customers (6 months or less) always churn."""
    tenure = list(range(1, 13)) * 10
    contract = ["Month-to-month"] * 60 + ["Two year"] * 60
    customers = pd.DataFrame({"tenure": tenure, "contract": contract})
    churned = customers["contract"].eq("Month-to-month") & customers["tenure"].le(6)
    return customers.assign(
        customer_id=range(120), churn=churned.map({True: "Yes", False: "No"})
    )


def test_target_and_id_are_not_features():
    X, y = split_features_target(make_customers())
    assert not {"customer_id", "churn"} & set(X.columns)
    assert y.sum() == 30


def test_rule_ranks_monthly_customers_first_then_newest():
    X = pd.DataFrame(
        {"contract": ["Two year", "Month-to-month", "Month-to-month"], "tenure": [0, 72, 1]}
    )
    scores = NewestMonthlyFirst().fit(X, None).decision_function(X)
    assert np.argsort(-scores).tolist() == [2, 1, 0]


def test_cross_validation_returns_one_row_per_fold():
    X, y = split_features_target(make_customers())
    results, scores = cross_validate_model(NewestMonthlyFirst(), X, y)
    assert scores.notna().all()
    assert results["fold"].tolist() == [1, 2, 3, 4, 5]
    assert results["pr_auc"].tolist() == [1.0] * 5
