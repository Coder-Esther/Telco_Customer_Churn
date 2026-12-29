"""Retention dashboard.

Run from the project folder:  streamlit run streamlit_app.py
"""

from dataclasses import replace

import pandas as pd
import streamlit as st

from src.config import CONTACT_SHARE, SCORED_CUSTOMERS_CSV
from src.export_power_bi import summarise_segments
from src.retention import (
    Assumptions,
    break_even_success_rate,
    choose_contacts,
    summarise_plan,
)

st.set_page_config(
    page_title="Customer retention dashboard", page_icon=":material/support_agent:", layout="wide"
)


@st.cache_data
def load_customers(modified_time):
    """Read the scored customers. A new file time makes Streamlit read it again."""
    return pd.read_csv(SCORED_CUSTOMERS_CSV)


st.title("Customer retention dashboard")
st.caption("Based on IBM's sample data about a fictional telecom company.")

if not SCORED_CUSTOMERS_CSV.exists():
    st.error("Follow the steps under 'Run it' in the README first.", title="No data found")
    st.stop()

customers = load_customers(SCORED_CUSTOMERS_CSV.stat().st_mtime)
current = customers[customers["churn"] == "No"]

# --- Assumptions -------------------------------------------------------------
defaults = Assumptions()
with st.sidebar:
    st.header("Assumptions")
    st.caption("These are guesses, not facts from the data. Change them to see what happens.")
    offer_cost = st.slider(
        "Offer cost per customer ($)", 5, 150, int(defaults.offer_cost), step=5,
        help="Paid for everyone we contact, whether or not the offer works.",
    )
    success_pct = st.slider(
        "Offer success rate (%)", 0, 50, round(defaults.success_rate * 100),
        help="Of the customers who would have left, the share who stay because of the offer.",
    )
    months_kept = st.slider(
        "Extra months a saved customer stays", 1, 36, int(defaults.months_kept)
    )
    margin_pct = st.slider(
        "Profit margin (%)", 5, 100, round(defaults.profit_margin * 100), step=5,
        help="The share of the monthly charge that is profit.",
    )
    share_pct = st.slider(
        "Most customers we can contact (%)", 1, 50, round(CONTACT_SHARE * 100),
        help="A share of current customers.",
    )

assumptions = Assumptions(
    offer_cost=offer_cost,
    success_rate=success_pct / 100,
    months_kept=months_kept,
    profit_margin=margin_pct / 100,
)
max_contacts = round(len(current) * share_pct / 100)
contacts = choose_contacts(current, assumptions, max_contacts)

# --- Headline numbers --------------------------------------------------------
net_value = contacts["expected_net_value"].sum()
break_even = break_even_success_rate(contacts, assumptions)
with st.container(horizontal=True):
    st.metric("Customers to contact", f"{len(contacts):,}", border=True,
              help=f"Your limit is {max_contacts:,}. We stop earlier if the next customer "
                   "would cost more than they are expected to bring in.")
    st.metric("Total offer cost", f"${offer_cost * len(contacts):,.0f}", border=True)
    st.metric("Expected value after costs", f"${net_value:,.0f}", border=True)
    st.metric("Break-even success rate", "None" if contacts.empty else f"{break_even:.1%}",
              border=True, help="The offer must work at least this often for this list to pay off.")

if contacts.empty:
    st.warning("With these assumptions, every offer is expected to lose money.",
               title="Contact nobody")
else:
    st.info("These values depend on the assumptions in the sidebar. Run an A/B test before "
            "a full launch.", title="An estimate, not a promise")

contact_tab, what_if_tab, segment_tab = st.tabs(["Contact list", "What if?", "Segments"])

# --- Contact list ------------------------------------------------------------
with contact_tab:
    chosen_segments = st.pills(
        "Show segments", sorted(current["segment"].unique()), selection_mode="multi",
        help="Choose none to show all. Ranks do not change.",
    )
    shown = contacts[contacts["segment"].isin(chosen_segments)] if chosen_segments else contacts
    shown = shown[["rank", "customer_id", "suggested_offer", "risk", "monthly_charges",
                   "expected_net_value", "segment", "contract", "tenure"]]
    st.dataframe(
        shown.round({"risk": 2}),
        hide_index=True,
        height=460,
        alt="Current customers to contact, best first",
        column_config={
            "rank": "Rank",
            "customer_id": "Customer ID",
            "segment": "Segment",
            "risk": st.column_config.ProgressColumn(
                "Churn risk", min_value=0, max_value=1, format="percent"),
            "monthly_charges": st.column_config.NumberColumn("Monthly charge", format="dollar"),
            "tenure": "Tenure (months)",
            "contract": "Contract",
            "expected_net_value": st.column_config.NumberColumn(
                "Expected value after cost", format="dollar"),
            "suggested_offer": "Offer to test",
        },
    )
    st.download_button(
        "Download this list", shown.round(4).to_csv(index=False), "contact_list.csv",
        "text/csv", icon=":material/download:", disabled=shown.empty,
    )
    st.caption("The offers are ideas to test. We do not know yet whether any of them work.")

# --- What if -----------------------------------------------------------------
with what_if_tab:
    st.subheader("What if the offer works more or less often?")
    rates = range(0, 51, 5)
    what_if = pd.DataFrame(
        {
            "success_rate": [f"{rate}%" for rate in rates],
            "net_value": [
                summarise_plan(current, replace(assumptions, success_rate=rate / 100),
                               max_contacts)["expected_net_value"]
                for rate in rates
            ],
        }
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "dataset": {"source": what_if},
            "xAxis": {"type": "category", "name": "Offer success rate",
                      "nameLocation": "middle", "nameGap": 32},
            "yAxis": {"axisLabel": {"formatter": "dollar"}},
            "series": [{"type": "bar", "name": "Expected value after costs", "barWidth": 24}],
        },
        alt="Expected value after costs rises as the offer success rate rises",
    )
    st.caption("The other assumptions stay as set in the sidebar. A value of zero means "
               "contacting nobody is the best choice.")

# --- Segments ----------------------------------------------------------------
with segment_tab:
    st.subheader("Which types of customers leave most?")
    segments = summarise_segments(customers)
    st.echarts_chart(
        {
            "tooltip": {"valueFormatter": "percent"},
            "dataset": {"source": segments[["segment", "churn_rate"]]},
            "xAxis": {"type": "category"},
            "yAxis": {"axisLabel": {"formatter": "percent"}},
            "series": [{"type": "bar", "name": "Churn rate", "barWidth": 48,
                        "label": {"show": True, "position": "top", "formatter": "percent"}}],
        },
        alt="Churn rate by segment, highest for newer internet customers",
    )
    st.dataframe(
        segments,
        hide_index=True,
        alt="Size, churn and charges for each segment",
        column_config={
            "segment": "Segment",
            "customers": st.column_config.NumberColumn("Customers", format="localized"),
            "churned": st.column_config.NumberColumn("Left", format="localized"),
            "churn_rate": st.column_config.NumberColumn("Churn rate", format="percent"),
            "average_tenure": st.column_config.NumberColumn("Average tenure (months)", format="%.1f"),
            "average_monthly_charge": st.column_config.NumberColumn(
                "Average monthly charge", format="dollar"),
            "monthly_charges_lost": st.column_config.NumberColumn(
                "Monthly charges lost", format="dollar"),
        },
    )
    st.caption("All customers in the snapshot, including those who left.")
