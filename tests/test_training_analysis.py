import numpy as np
import pandas as pd
import pytest

from olist_risk.training.analysis import (
    feature_drift_table,
    label_known_date,
    monthly_summary,
    performance_by_month,
    population_stability_index,
)
from olist_risk.training.data import coerce_types
from training_helpers import make_feature_frame


def _frame(n=6000):
    return coerce_types(make_feature_frame(n, start="2017-01-01", freq="3h"))


def test_label_known_date_is_the_delivery_date():
    frame = pd.DataFrame(
        {
            "purchase_ts": pd.to_datetime(["2018-01-01 10:00", "2018-01-05 23:00"]),
            "promised_days": [14.0, 10.0],
            "label_delay_days": [-5.0, 3.0],
        }
    )
    known = label_known_date(frame)
    assert list(known) == [pd.Timestamp("2018-01-10"), pd.Timestamp("2018-01-18")]


def test_label_known_date_is_missing_without_an_outcome():
    frame = pd.DataFrame(
        {
            "purchase_ts": pd.to_datetime(["2018-01-01"]),
            "promised_days": [14.0],
            "label_delay_days": [np.nan],
        }
    )
    assert label_known_date(frame).isna().all()


def test_monthly_summary_counts_every_order_once():
    frame = _frame()
    summary = monthly_summary(frame)
    assert summary["orders"].sum() == len(frame)
    assert summary["labeled"].sum() == frame["label_is_late"].notna().sum()
    assert summary["late_rate"].between(0, 1).all()
    assert summary["month"].is_monotonic_increasing
    assert summary["cold_start_share"].between(0, 1).all()


def test_psi_is_zero_for_identical_samples_and_large_for_shifted_ones():
    rng = np.random.default_rng(0)
    sample = rng.normal(0, 1, 5000)
    assert population_stability_index(sample, sample) == pytest.approx(0.0, abs=1e-9)
    shifted = rng.normal(2, 1, 5000)
    assert population_stability_index(sample, shifted) > 0.25


def test_psi_handles_gaps_and_constant_features():
    rng = np.random.default_rng(1)
    values = pd.Series(rng.normal(0, 1, 1000))
    values[::10] = np.nan
    assert population_stability_index(values, values) == pytest.approx(0.0, abs=1e-9)
    assert population_stability_index(pd.Series([1.0] * 50), pd.Series([1.0] * 50)) == 0.0
    assert np.isnan(population_stability_index(pd.Series([], dtype=float), values))


def test_drift_table_ranks_the_shifted_feature_first():
    rng = np.random.default_rng(2)
    reference = pd.DataFrame({"stable": rng.normal(0, 1, 3000), "moved": rng.normal(0, 1, 3000)})
    other = pd.DataFrame({"stable": rng.normal(0, 1, 3000), "moved": rng.normal(1.5, 1, 3000)})
    table = feature_drift_table(reference, other, ["stable", "moved"])
    assert list(table["feature"]) == ["moved", "stable"]
    assert table.loc[0, "psi"] > 0.25
    assert table.loc[1, "psi"] < 0.1


def test_performance_by_month_reports_lift_and_skips_thin_or_one_class_months():
    frame = _frame()
    rng = np.random.default_rng(3)
    scores = frame["label_is_late"].to_numpy() * 0.4 + rng.random(len(frame)) * 0.5
    table = performance_by_month(frame, scores, min_rows=200)
    assert len(table) > 5
    assert (table["roc_auc"] > 0.6).all()
    np.testing.assert_allclose(table["lift"], table["pr_auc"] / table["late_rate"])
    assert performance_by_month(frame, scores, min_rows=10**9).empty
