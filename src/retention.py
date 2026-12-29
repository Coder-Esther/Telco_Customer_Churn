"""Decide who to contact, and estimate whether it is worth the cost.

None of the values in Assumptions come from the data. They are starting guesses
that the manager should replace, and only an experiment can confirm them.

Run from the project folder:  python -m src.retention
"""

from dataclasses import dataclass, replace
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import (
    CLEAN_CSV,
    CONTACT_LIST_CSV,
    CONTACT_SHARE,
    CV_PREDICTIONS_CSV,
    SCORED_CUSTOMERS_CSV,
    SEGMENTS_CSV,
    TEST_PREDICTIONS_CSV,
)


@dataclass(frozen=True)
class Assumptions:
    """Business guesses, not facts. Money is in US dollars."""

    offer_cost: float = 50.0  # for each customer contacted, whether or not it works
    success_rate: float = 0.20  # share of would-be churners who stay due to the offer
    months_kept: float = 12.0  # extra months a saved customer stays
    profit_margin: float = 0.50  # share of the monthly charge that is profit

    def __post_init__(self):
        if self.offer_cost < 0 or self.months_kept < 0:
            raise ValueError("offer_cost and months_kept cannot be negative")
        for name in ("success_rate", "profit_margin"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


def customer_value(monthly_charges, assumptions):
    """Return the profit from keeping a customer who would have left."""
    return monthly_charges * assumptions.months_kept * assumptions.profit_margin


def expected_net_value(risk, monthly_charges, assumptions):
    """Return the expected profit from contacting a customer, after the offer cost.

    chance they would leave x chance the offer works x value of keeping them - cost
    """
    value = customer_value(monthly_charges, assumptions)
    return risk * assumptions.success_rate * value - assumptions.offer_cost


def choose_contacts(customers, assumptions, max_contacts):
    """Return the customers worth contacting, best first.

    We stop at max_contacts, or earlier if the next customer is expected to cost
    more than they bring in.
    """
    net = expected_net_value(customers["risk"], customers["monthly_charges"], assumptions)
    ranked = customers.assign(expected_net_value=net).sort_values(
        ["expected_net_value", "customer_id"], ascending=[False, True]
    )
    worth_it = ranked[ranked["expected_net_value"] > 0]
    return worth_it.head(max_contacts).assign(
        rank=lambda table: range(1, len(table) + 1)
    )


def backtest_net_value(contacted, assumptions):
    """Return the net value using who really churned, instead of predicted risk.

    The success rate is still an assumption, because nobody received an offer.
    """
    churned = contacted["churn"].eq("Yes")
    value = customer_value(contacted["monthly_charges"], assumptions)
    saved = (churned * assumptions.success_rate * value).sum()
    return saved - assumptions.offer_cost * len(contacted)


def suggest_offer(customers):
    """Suggest an offer to TEST for each customer. We do not know if any will work."""
    monthly = customers["contract"].eq("Month-to-month")
    no_help = (
        customers["internet_service"].ne("No")
        & customers["online_security"].eq("No")
        & customers["tech_support"].eq("No")
    )
    return np.select(
        [monthly & no_help, monthly],
        ["Free trial of security and tech support", "Discount for a one-year contract"],
        default="Check-in call and loyalty discount",
    )


def sample_size_per_group(churn_rate, success_rate, power=0.80, significance=0.05):
    """Return the customers needed in each A/B group to detect the success rate.

    Uses the standard formula for comparing two proportions.
    """
    with_offer = churn_rate * (1 - success_rate)
    spread = churn_rate * (1 - churn_rate) + with_offer * (1 - with_offer)
    z_total = norm.ppf(1 - significance / 2) + norm.ppf(power)
    return ceil(z_total**2 * spread / (churn_rate - with_offer) ** 2)


def summarise_plan(customers, assumptions, max_contacts):
    """Return the headline numbers for one set of assumptions."""
    contacts = choose_contacts(customers, assumptions, max_contacts)
    return {
        "customers_contacted": len(contacts),
        "total_cost": assumptions.offer_cost * len(contacts),
        "expected_net_value": contacts["expected_net_value"].sum(),
    }


def break_even_success_rate(contacts, assumptions):
    """Return the success rate at which contacting this list makes no profit or loss."""
    value = customer_value(contacts["monthly_charges"], assumptions)
    possible_gain = (contacts["risk"] * value).sum()
    if possible_gain == 0:
        return float("nan")
    return assumptions.offer_cost * len(contacts) / possible_gain


def change_assumptions(customers, base, max_contacts, changes):
    """Recalculate the plan, changing one assumption at a time."""
    rows = []
    for name, values in changes.items():
        for value in values:
            plan = summarise_plan(customers, replace(base, **{name: value}), max_contacts)
            rows.append({"assumption": name, "value": value, **plan})
    return pd.DataFrame(rows)


def load_scored_customers():
    """Return every customer with a risk from a model not fitted on them."""
    cv = pd.read_csv(CV_PREDICTIONS_CSV)[["customer_id", "Logistic regression"]]
    cv = cv.rename(columns={"Logistic regression": "risk"}).assign(source="train")
    test = pd.read_csv(TEST_PREDICTIONS_CSV)[["customer_id", "risk"]].assign(source="test")
    return (
        pd.read_csv(CLEAN_CSV)
        .merge(pd.concat([cv, test]), on="customer_id", validate="one_to_one")
        .merge(pd.read_csv(SEGMENTS_CSV), on="customer_id", validate="one_to_one")
    )


def main():
    customers = load_scored_customers()
    customers["suggested_offer"] = suggest_offer(customers)
    customers.to_csv(SCORED_CUSTOMERS_CSV, index=False)

    current = customers[customers["churn"] == "No"]
    max_contacts = round(len(current) * CONTACT_SHARE)
    contacts = choose_contacts(current, Assumptions(), max_contacts)
    columns = ["rank", "customer_id", "segment", "risk", "monthly_charges", "tenure",
               "contract", "expected_net_value", "suggested_offer"]
    contacts[columns].round(4).to_csv(CONTACT_LIST_CSV, index=False)

    print(f"{len(current):,} current customers, room to contact {max_contacts}")
    print(summarise_plan(current, Assumptions(), max_contacts))
    print(contacts[columns].head().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
