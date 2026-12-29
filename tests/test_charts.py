"""Tests for the churn-rate tables behind the charts."""

import pandas as pd
import pytest

from src.charts import add_bands, churn_rate_by, compare_services


def test_churn_rate_by_known_answer():
    customers = pd.DataFrame(
        {"contract": ["A", "A", "A", "A", "B"], "churn": ["Yes", "No", "No", "No", "Yes"]}
    )
    result = churn_rate_by(customers, "contract")
    assert result["customers"].tolist() == [4, 1]
    assert result["churn_rate"].tolist() == [25.0, 100.0]


@pytest.mark.parametrize(
    ("tenure", "band"), [(0, "0-6"), (6, "0-6"), (7, "7-12"), (72, "49-72")]
)
def test_tenure_band_edges(tenure, band):
    customers = pd.DataFrame({"tenure": [tenure], "monthly_charges": [50.0]})
    assert add_bands(customers).loc[0, "tenure_band"] == band


def test_compare_services_difference_is_with_minus_without():
    customers = pd.DataFrame(
        {"tech_support": ["No", "No", "Yes", "Yes"], "churn": ["Yes", "Yes", "Yes", "No"]}
    )
    result = compare_services(customers, {"tech_support": "Tech support"})
    assert result.loc["Tech support", "difference"] == -50.0
