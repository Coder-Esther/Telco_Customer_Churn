"""Export clean CSV files for Power BI.

Run from the project folder:  python -m src.export_power_bi
"""

import pandas as pd

from src.config import CONTACT_SHARE, POWER_BI_DIR, SCORED_CUSTOMERS_CSV
from src.retention import Assumptions, change_assumptions, choose_contacts

CUSTOMER_COLUMNS = [
    "customer_id", "status", "segment", "risk", "risk_band", "monthly_charges", "tenure",
    "contract", "internet_service", "online_security", "tech_support", "payment_method",
    "senior_citizen", "suggested_offer",
]
CHANGES = {
    "offer_cost": [25, 50, 75, 100],
    "success_rate": [0.05, 0.10, 0.15, 0.20, 0.30],
    "months_kept": [6, 12, 18, 24],
    "profit_margin": [0.30, 0.50, 0.70],
}


def summarise_segments(customers):
    """Return one row per segment, for all customers in the snapshot."""
    churned = customers["churn"].eq("Yes")
    table = customers.assign(
        churned=churned, lost=customers["monthly_charges"].where(churned, 0)
    ).groupby("segment").agg(
        customers=("churned", "size"),
        churned=("churned", "sum"),
        churn_rate=("churned", "mean"),
        average_tenure=("tenure", "mean"),
        average_monthly_charge=("monthly_charges", "mean"),
        monthly_charges_lost=("lost", "sum"),
    )
    return table.sort_values("churn_rate", ascending=False).reset_index()


def make_exports(customers, assumptions, contact_share=CONTACT_SHARE):
    """Return every Power BI table, by file name."""
    customers = customers.assign(
        status=customers["churn"].map({"Yes": "Left", "No": "Current"}),
        risk_band=pd.cut(customers["risk"], [0, 0.3, 0.6, 1],
                         labels=["Low", "Medium", "High"], include_lowest=True),
    )
    current = customers[customers["status"] == "Current"]
    max_contacts = round(len(current) * contact_share)
    contacts = choose_contacts(current, assumptions, max_contacts)
    return {
        "customers": customers[CUSTOMER_COLUMNS],
        "segments": summarise_segments(customers),
        # Only the ID and plan columns: Power BI can look up the rest in customers.csv.
        "contact_list": contacts[["customer_id", "rank", "expected_net_value"]],
        "assumptions": pd.DataFrame(vars(assumptions).items(), columns=["assumption", "value"]),
        "changed_assumptions": change_assumptions(current, assumptions, max_contacts, CHANGES),
    }


def main():
    POWER_BI_DIR.mkdir(parents=True, exist_ok=True)
    tables = make_exports(pd.read_csv(SCORED_CUSTOMERS_CSV), Assumptions())
    for name, table in tables.items():
        # Rates stay as decimals (0.25), so Power BI can format them as percentages.
        table.round(4).to_csv(POWER_BI_DIR / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(table):,} rows, {table.shape[1]} columns")


if __name__ == "__main__":
    main()
