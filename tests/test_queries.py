"""Tests for the SQL queries."""

import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from src.cleaning import clean_customers, load_raw
from src.config import RAW_CSV, SQL_DIR
from src.run_queries import load_customers, run_query

needs_raw_data = pytest.mark.skipif(not RAW_CSV.exists(), reason="raw data not present")


def run_on(customers, query_name):
    """Run one query against a temporary in-memory database."""
    with closing(sqlite3.connect(":memory:")) as connection:
        load_customers(customers, connection)
        return run_query(SQL_DIR / f"{query_name}.sql", connection)


@pytest.fixture
def small_customers():
    """Four monthly customers (one churned) and two yearly ones (one churned)."""
    return pd.DataFrame(
        {
            "contract": ["Month-to-month"] * 4 + ["One year"] * 2,
            "churn": ["Yes", "No", "No", "No", "Yes", "No"],
            "monthly_charges": [30.0, 10.0, 20.0, 40.0, 70.0, 30.0],
        }
    )


def test_churn_by_contract_known_answer(small_customers):
    result = run_on(small_customers, "01_churn_by_contract").set_index("contract")
    assert result.loc["Month-to-month", "churn_rate_pct"] == 25.0
    assert result.loc["One year", "churn_rate_pct"] == 50.0
    assert result["share_of_churners_pct"].tolist() == [50.0, 50.0]


def test_revenue_lost_known_answer(small_customers):
    result = run_on(small_customers, "02_monthly_revenue_lost").set_index("contract")
    assert result.loc["Month-to-month", "revenue_lost"] == 30.0
    assert result.loc["One year", "revenue_lost"] == 70.0
    assert result["total_lost_pct"].tolist() == [50.0, 50.0]


@needs_raw_data
def test_sql_totals_match_pandas():
    customers = clean_customers(load_raw())
    churned = customers[customers["churn"] == "Yes"]

    for name in ["01_churn_by_contract", "03_churn_by_tenure"]:
        result = run_on(customers, name)
        assert result["customers"].sum() == len(customers)
        assert result["churned"].sum() == len(churned)

    lost = churned["monthly_charges"].sum()
    for name in ["02_monthly_revenue_lost", "07_churn_by_spending_group"]:
        assert run_on(customers, name)["revenue_lost"].sum() == pytest.approx(lost)

    internet = customers[customers["internet_service"] != "No"]
    addons = run_on(customers, "05_churn_by_number_of_addons")
    assert addons["customers"].sum() == len(internet)

    for name in ["04_contract_and_internet", "06_payment_method_within_contract"]:
        assert run_on(customers, name)["customers"].sum() == len(customers)


@needs_raw_data
def test_contact_list_only_has_current_monthly_customers():
    customers = clean_customers(load_raw())
    top = run_on(customers, "08_top_current_customers")
    details = customers.set_index("customer_id").loc[top["customer_id"]]
    assert set(details["churn"]) == {"No"}
    assert set(details["contract"]) == {"Month-to-month"}
    assert top.groupby("internet_service").size().tolist() == [3, 3, 3]
