"""Tests that run the real dashboard without a browser."""

import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT, SCORED_CUSTOMERS_CSV

pytestmark = pytest.mark.skipif(
    not SCORED_CUSTOMERS_CSV.exists(), reason="scored customers not created yet"
)


@pytest.fixture
def app():
    return AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=30).run()


def slider(app, label):
    return next(s for s in app.sidebar.slider if s.label.startswith(label))


def metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def test_dashboard_opens_with_a_contact_list(app):
    assert not app.exception
    assert metric(app, "Customers to contact") != "0"


def test_offer_that_never_works_means_contact_nobody(app):
    slider(app, "Offer success rate").set_value(0).run()
    assert not app.exception
    assert metric(app, "Customers to contact") == "0"
    assert metric(app, "Break-even success rate") == "None"
    assert len(app.warning) == 1


def test_contact_limit_changes_the_list(app):
    slider(app, "Most customers").set_value(1).run()
    assert metric(app, "Customers to contact") == "52"  # 1% of 5,174 current customers


def test_segment_filter_only_shows_that_segment(app):
    app.pills[0].set_value(["Established internet"]).run()
    assert not app.exception
    assert set(app.dataframe[0].value["segment"]) == {"Established internet"}
