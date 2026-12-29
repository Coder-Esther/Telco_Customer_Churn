"""Tests for the train/test split, using made-up customers."""

import pandas as pd

from src.prepare_data import split_customers


def make_customers():
    """1,000 customers, 25% of whom churned."""
    return pd.DataFrame(
        {
            "customer_id": range(1000),
            "churn": ["Yes"] * 250 + ["No"] * 750,
        }
    )


def test_every_customer_is_in_exactly_one_set():
    train, test = split_customers(make_customers())
    assert len(train) == 800
    assert len(test) == 200
    assert set(train["customer_id"]).isdisjoint(test["customer_id"])


def test_churn_rate_is_the_same_in_both_sets():
    for data in split_customers(make_customers()):
        assert (data["churn"] == "Yes").mean() == 0.25


def test_split_is_repeatable():
    first_train, _ = split_customers(make_customers())
    second_train, _ = split_customers(make_customers())
    pd.testing.assert_frame_equal(first_train, second_train)
