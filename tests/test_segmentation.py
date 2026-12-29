"""Tests for the customer segmentation."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.cleaning import INTERNET_ADDONS
from src.segmentation import (
    CATEGORIES,
    CATEGORY_WEIGHT,
    NUMBERS,
    assign_clusters,
    fit_clusters,
    make_inputs,
    mixed_distances,
    name_segments,
)


def make_group(size, tenure, charge, internet, addon):
    group = pd.DataFrame(
        {
            "tenure": np.linspace(tenure, tenure + 4, size),
            "monthly_charges": np.linspace(charge, charge + 4, size),
            "internet_service": internet,
            "multiple_lines": "No",
        }
    )
    return group.assign(**{column: addon for column in INTERNET_ADDONS})


def make_customers():
    """Three obviously different groups of 20 customers."""
    return pd.concat(
        [
            make_group(20, 30, 20, "No", "No internet service"),
            make_group(20, 2, 70, "Fiber optic", "No"),
            make_group(20, 60, 100, "Fiber optic", "Yes"),
        ],
        ignore_index=True,
    )


def test_churn_and_ids_are_not_inputs():
    assert not {"churn", "customer_id"} & set(NUMBERS + CATEGORIES)


def test_obvious_groups_are_found_and_named():
    customers = make_customers()
    inputs = make_inputs(customers, StandardScaler().fit(customers[NUMBERS]))
    labels = assign_clusters(fit_clusters(inputs, 3), inputs)
    names = pd.Series(labels).map(name_segments(customers, labels))

    expected = ["Mostly phone-only"] * 20 + ["Newer internet"] * 20 + ["Established internet"] * 20
    assert names.tolist() == expected


def test_names_do_not_depend_on_cluster_numbers():
    customers = make_customers()
    names = name_segments(customers, [2] * 20 + [0] * 20 + [1] * 20)
    assert names == {2: "Mostly phone-only", 0: "Newer internet", 1: "Established internet"}


def test_mixed_distance_known_answer():
    # Same numbers except a gap of 2 in one of them, and two different categories.
    same = ["a"] * (len(CATEGORIES) - 2)
    inputs = np.array([[0.0, 0.0, "a", "a", *same], [2.0, 0.0, "b", "b", *same]], dtype=object)
    distances = mixed_distances(inputs)
    assert distances[0, 0] == 0
    assert distances[0, 1] == 2**2 + 2 * CATEGORY_WEIGHT
