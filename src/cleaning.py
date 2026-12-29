"""Load, clean and check the customer data.

Every rule here is explained in reports/cleaning_log.md.
"""

import re

import pandas as pd

from src.config import RAW_CSV

INTERNET_ADDONS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]

YES_NO = {"Yes", "No"}

# The only values we expect in each category column.
ALLOWED_VALUES = {
    "gender": {"Female", "Male"},
    "senior_citizen": YES_NO,
    "partner": YES_NO,
    "dependents": YES_NO,
    "phone_service": YES_NO,
    "multiple_lines": YES_NO | {"No phone service"},
    "internet_service": {"DSL", "Fiber optic", "No"},
    **{column: YES_NO | {"No internet service"} for column in INTERNET_ADDONS},
    "contract": {"Month-to-month", "One year", "Two year"},
    "paperless_billing": YES_NO,
    "payment_method": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    "churn": YES_NO,
}


def load_raw(path=RAW_CSV):
    """Read the raw CSV without changing anything."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. See the Data section of the README."
        )
    return pd.read_csv(path)


def to_snake_case(name):
    """Turn a name like 'MonthlyCharges' into 'monthly_charges'."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()


def clean_customers(raw):
    """Return a cleaned copy of the raw data. No rows are removed."""
    df = raw.rename(columns=to_snake_case)

    # Remove stray spaces, so " " becomes "" and "Yes " becomes "Yes".
    for column in df.select_dtypes(exclude="number").columns:
        df[column] = df[column].str.strip()

    # A blank total is only filled with 0 when the customer has 0 months of tenure.
    # Any other blank stays missing, so check_customers() will stop with an error.
    is_blank = df["total_charges"].isin([""])
    is_new = df["tenure"] == 0
    df["total_charges"] = df["total_charges"].mask(is_blank & is_new, "0")
    df["total_charges"] = df["total_charges"].mask(is_blank & ~is_new)
    df["total_charges"] = pd.to_numeric(df["total_charges"])

    # Match the Yes/No style of the other columns. It is a category, not a quantity.
    df["senior_citizen"] = df["senior_citizen"].map({0: "No", 1: "Yes"})

    return df


def check_customers(df):
    """Raise a ValueError listing every problem found in the cleaned data."""
    problems = []

    missing = df.isna().sum()
    for column, count in missing[missing > 0].items():
        problems.append(f"{column}: {count} missing values")

    if df["customer_id"].duplicated().any():
        problems.append("customer_id: duplicate IDs")

    for column, allowed in ALLOWED_VALUES.items():
        unexpected = set(df[column].dropna()) - allowed
        if unexpected:
            problems.append(f"{column}: unexpected values {sorted(unexpected)}")

    if (df["tenure"] < 0).any():
        problems.append("tenure: negative values")
    if (df["monthly_charges"] <= 0).any():
        problems.append("monthly_charges: zero or negative values")
    if (df["total_charges"] < 0).any():
        problems.append("total_charges: negative values")

    # Columns that describe the same thing must agree with each other.
    no_phone = df["phone_service"] == "No"
    if (no_phone != (df["multiple_lines"] == "No phone service")).any():
        problems.append("multiple_lines: disagrees with phone_service")

    no_internet = df["internet_service"] == "No"
    for column in INTERNET_ADDONS:
        if (no_internet != (df[column] == "No internet service")).any():
            problems.append(f"{column}: disagrees with internet_service")

    if problems:
        raise ValueError("Data checks failed:\n- " + "\n- ".join(problems))
