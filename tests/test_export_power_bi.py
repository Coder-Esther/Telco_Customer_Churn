"""Tests for the Power BI tables, using made-up customers."""

import pandas as pd
import pytest

from src.export_power_bi import CUSTOMER_COLUMNS, make_exports
from src.retention import Assumptions


@pytest.fixture
def tables():
    customers = pd.DataFrame(
        {
            "customer_id": ["a", "b", "c", "d"],
            "churn": ["Yes", "No", "No", "No"],
            "segment": ["New", "New", "Old", "Old"],
            "risk": [0.9, 0.8, 0.5, 0.0],
            "monthly_charges": [100.0, 100.0, 50.0, 20.0],
            "tenure": [1, 2, 30, 60],
        }
    )
    for column in CUSTOMER_COLUMNS:
        if column not in [*customers, "status", "risk_band"]:
            customers[column] = "x"
    return make_exports(customers, Assumptions(), contact_share=1.0)


def test_customers_have_unique_ids_and_no_blanks(tables):
    assert tables["customers"]["customer_id"].is_unique
    assert not tables["customers"].isna().any().any()
    assert tables["customers"]["risk_band"].tolist() == ["High", "High", "Medium", "Low"]


def test_contact_list_never_includes_customers_who_left(tables):
    assert tables["contact_list"]["customer_id"].tolist() == ["b"]


def test_segment_summary_known_answer(tables):
    new = tables["segments"].set_index("segment").loc["New"]
    assert new["churn_rate"] == 0.5
    assert new["monthly_charges_lost"] == 100
