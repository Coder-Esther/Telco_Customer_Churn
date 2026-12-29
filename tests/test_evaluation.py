"""Tests for calibration, reach and the 95% ranges, using made-up results."""

import numpy as np
import pytest

from src.evaluation import bootstrap_metrics, calibration_table, share_reached


def test_calibration_table_known_answer():
    table = calibration_table([0, 0, 0, 1], [0.1, 0.1, 0.6, 0.8], n_groups=2)
    assert table["customers"].tolist() == [2, 2]
    assert table["predicted"].tolist() == pytest.approx([0.1, 0.7])
    assert table["actual"].tolist() == [0.0, 0.5]


def test_calibration_table_handles_tied_risks():
    assert calibration_table([0, 1] * 10, [0.5] * 20)["customers"].tolist() == [2] * 10


def test_share_reached_known_answer():
    y = [1, 1, 0, 0]
    assert share_reached(y, [4, 3, 2, 1], [0.25, 0.5, 1.0]) == [0.5, 1.0, 1.0]


def make_results():
    """A model that ranks churners well, and a rule that is random."""
    rng = np.random.default_rng(0)
    y = np.array([1] * 100 + [0] * 300)
    return y, y + rng.normal(0, 0.5, 400), rng.normal(0, 1, 400)


def test_ranges_contain_the_estimate_and_show_a_clear_gap():
    results = bootstrap_metrics(*make_results(), n_resamples=200)
    assert (results["low"] <= results["estimate"]).all()
    assert (results["estimate"] <= results["high"]).all()
    gap = results.set_index(["name", "metric"]).loc[("Difference", "pr_auc")]
    assert gap["low"] > 0


def test_ranges_are_repeatable():
    first = bootstrap_metrics(*make_results(), n_resamples=20)
    second = bootstrap_metrics(*make_results(), n_resamples=20)
    assert first.equals(second)
