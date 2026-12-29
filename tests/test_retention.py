"""Tests for the retention calculation, using numbers we can check by hand."""

import pandas as pd
import pytest

from src.retention import (
    Assumptions,
    backtest_net_value,
    break_even_success_rate,
    change_assumptions,
    choose_contacts,
    customer_value,
    expected_net_value,
    sample_size_per_group,
    suggest_offer,
)

EXAMPLE = Assumptions(offer_cost=50, success_rate=0.2, months_kept=12, profit_margin=0.5)


@pytest.fixture
def customers():
    return pd.DataFrame(
        {
            "customer_id": ["low", "high", "middle"],
            "risk": [0.1, 0.8, 0.6],
            "monthly_charges": [100.0, 100.0, 100.0],
            "churn": ["No", "Yes", "No"],
        }
    )


def test_customer_value_known_answer():
    assert customer_value(100, EXAMPLE) == 600  # 100 x 12 months x 50% profit


def test_expected_net_value_known_answer():
    # 0.8 x 0.2 x 600 = 96, minus the 50 offer.
    assert expected_net_value(0.8, 100, EXAMPLE) == pytest.approx(46)


def test_offer_that_never_works_loses_its_full_cost():
    never_works = Assumptions(offer_cost=50, success_rate=0)
    assert expected_net_value(0.9, 100, never_works) == -50


def test_contacts_are_ranked_and_unprofitable_ones_left_out(customers):
    contacts = choose_contacts(customers, EXAMPLE, max_contacts=10)
    assert contacts["customer_id"].tolist() == ["high", "middle"]
    assert contacts["rank"].tolist() == [1, 2]


def test_contact_limit_is_respected(customers):
    assert choose_contacts(customers, EXAMPLE, max_contacts=1)["customer_id"].tolist() == ["high"]


def test_nobody_is_contacted_when_the_offer_costs_too_much(customers):
    expensive = Assumptions(offer_cost=1000)
    assert choose_contacts(customers, expensive, max_contacts=10).empty


def test_ranking_uses_charges_as_well_as_risk():
    customers = pd.DataFrame(
        {"customer_id": ["risky", "valuable"], "risk": [0.9, 0.7], "monthly_charges": [60.0, 110.0]}
    )
    contacts = choose_contacts(customers, EXAMPLE, max_contacts=2)
    assert contacts["customer_id"].tolist() == ["valuable", "risky"]


def test_backtest_counts_only_real_churners(customers):
    # One real churner: 0.2 x 600 = 120. Three offers cost 150.
    assert backtest_net_value(customers, EXAMPLE) == pytest.approx(-30)


def test_changing_one_assumption_leaves_the_rest_alone(customers):
    table = change_assumptions(customers, EXAMPLE, 10, {"offer_cost": [50, 80]})
    # At a cost of 80, only "high" is worth it: 96 - 80 = 16.
    assert table["customers_contacted"].tolist() == [2, 1]
    assert table["expected_net_value"].tolist() == pytest.approx([68, 16])


def test_break_even_known_answer(customers):
    # Risks add up to 1.5, so a perfect offer would gain 1.5 x 600 = 900 and cost 150.
    assert break_even_success_rate(customers, EXAMPLE) == pytest.approx(150 / 900)


def test_break_even_with_nobody_contacted_is_missing(customers):
    assert pd.isna(break_even_success_rate(customers.head(0), EXAMPLE))


@pytest.mark.parametrize("bad", [{"success_rate": 1.5}, {"offer_cost": -1}])
def test_impossible_assumptions_are_rejected(bad):
    with pytest.raises(ValueError):
        Assumptions(**bad)


def test_sample_size_known_answer():
    # 50% against 40% churn, 80% power, 5% significance.
    # (1.96 + 0.8416)^2 x (0.25 + 0.24) / 0.1^2 = 384.6, rounded up.
    assert sample_size_per_group(0.5, 0.2) == 385


def test_suggested_offers():
    customers = pd.DataFrame(
        {
            "contract": ["Month-to-month", "Month-to-month", "Two year"],
            "internet_service": ["DSL", "No", "DSL"],
            "online_security": ["No", "No internet service", "No"],
            "tech_support": ["No", "No internet service", "No"],
        }
    )
    assert suggest_offer(customers).tolist() == [
        "Free trial of security and tech support",
        "Discount for a one-year contract",
        "Check-in call and loyalty discount",
    ]
