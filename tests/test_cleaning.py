"""Tests for the cleaning rules, using small made-up customers."""

import pandas as pd
import pytest

from src.cleaning import check_customers, clean_customers, to_snake_case


def make_raw(**changes):
    """Return one valid raw customer, with any columns changed as requested."""
    customer = {
        "customerID": "0001-AAAAA",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 10,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 50.0,
        "TotalCharges": "500.5",
        "Churn": "No",
    }
    return pd.DataFrame([customer | changes])


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("customerID", "customer_id"),
        ("StreamingTV", "streaming_tv"),
        ("MonthlyCharges", "monthly_charges"),
        ("tenure", "tenure"),
    ],
)
def test_column_names_become_snake_case(before, after):
    assert to_snake_case(before) == after


def test_valid_customer_passes_checks():
    df = clean_customers(make_raw())
    check_customers(df)
    assert df.loc[0, "total_charges"] == 500.5


def test_blank_total_becomes_zero_for_new_customer():
    df = clean_customers(make_raw(tenure=0, TotalCharges=" "))
    check_customers(df)
    assert df.loc[0, "total_charges"] == 0


def test_blank_total_is_an_error_for_existing_customer():
    df = clean_customers(make_raw(tenure=5, TotalCharges=" "))
    assert pd.isna(df.loc[0, "total_charges"])
    with pytest.raises(ValueError, match="total_charges: 1 missing"):
        check_customers(df)


def test_non_numeric_total_is_an_error():
    with pytest.raises(ValueError):
        clean_customers(make_raw(TotalCharges="unknown"))


@pytest.mark.parametrize(("before", "after"), [(0, "No"), (1, "Yes")])
def test_senior_citizen_becomes_yes_no(before, after):
    df = clean_customers(make_raw(SeniorCitizen=before))
    assert df.loc[0, "senior_citizen"] == after


def test_spaces_around_categories_are_removed():
    df = clean_customers(make_raw(Contract=" One year "))
    assert df.loc[0, "contract"] == "One year"


def test_cleaning_does_not_change_the_raw_data():
    raw = make_raw(tenure=0, TotalCharges=" ")
    original = raw.copy()
    clean_customers(raw)
    pd.testing.assert_frame_equal(raw, original)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"Contract": "Monthly"}, "contract: unexpected values"),
        ({"MonthlyCharges": 0.0}, "monthly_charges: zero or negative"),
        ({"PhoneService": "No"}, "multiple_lines: disagrees"),
        ({"InternetService": "No"}, "online_security: disagrees"),
    ],
)
def test_bad_data_is_reported(changes, message):
    with pytest.raises(ValueError, match=message):
        check_customers(clean_customers(make_raw(**changes)))


def test_duplicate_ids_are_reported():
    raw = pd.concat([make_raw(), make_raw()], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate IDs"):
        check_customers(clean_customers(raw))


def test_same_details_with_different_ids_are_kept():
    raw = pd.concat([make_raw(), make_raw(customerID="0002-BBBBB")], ignore_index=True)
    df = clean_customers(raw)
    check_customers(df)
    assert len(df) == 2
