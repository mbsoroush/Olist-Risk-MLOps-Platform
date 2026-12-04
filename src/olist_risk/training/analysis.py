"""Descriptive analysis of the feature table: drift over time and performance by month.

Plain pandas/numpy functions with no side effects. The notebooks only call these, so what a
notebook shows is exactly what the tests check.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from olist_risk.training.evaluate import rank_metrics


def label_known_date(frame: pd.DataFrame) -> pd.Series:
    """The date on which an order's label (late or not) became known: its delivery date.

    Reconstructed as purchase date + promised days + delay days. Orders without an outcome get
    NaT. A model trained "on day D" may only use orders whose label is known by D.
    """
    purchase_day = frame["purchase_ts"].dt.normalize()
    offset = pd.to_timedelta(frame["promised_days"] + frame["label_delay_days"], unit="D")
    return purchase_day + offset


def _share_zero(values: pd.Series) -> float:
    return float((values == 0).mean())


def monthly_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Orders, late rate and a few drivers per purchase month."""
    month = frame["purchase_ts"].dt.to_period("M").astype(str)
    grouped = frame.assign(month=month).groupby("month", sort=True)
    return pd.DataFrame(
        {
            "orders": grouped.size(),
            "labeled": grouped["label_is_late"].count(),
            "late_rate": grouped["label_is_late"].mean(),
            "promised_days": grouped["promised_days"].mean(),
            "distance_km": grouped["distance_km"].mean(),
            "cold_start_share": grouped["seller_hist_orders"].apply(_share_zero),
        }
    ).reset_index()


def population_stability_index(
    reference: pd.Series | np.ndarray,
    other: pd.Series | np.ndarray,
    bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """PSI between two samples of a numeric feature (reference quantile bins).

    Rule of thumb: below 0.1 stable, 0.1 to 0.25 some shift, above 0.25 a large shift.
    """
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    new = pd.Series(other).dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(new) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    actual = np.clip(np.histogram(new, edges)[0] / len(new), eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def feature_drift_table(
    reference: pd.DataFrame, other: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """How much each numeric feature moved from ``reference`` to ``other``."""
    rows = [
        {
            "feature": column,
            "psi": population_stability_index(reference[column], other[column]),
            "mean_reference": float(reference[column].mean()),
            "mean_other": float(other[column].mean()),
            "missing_reference": float(reference[column].isna().mean()),
            "missing_other": float(other[column].isna().mean()),
        }
        for column in columns
    ]
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def performance_by_month(
    frame: pd.DataFrame, scores: np.ndarray, min_rows: int = 200
) -> pd.DataFrame:
    """PR-AUC, ROC-AUC and lift (PR-AUC divided by the late rate) per purchase month."""
    month = frame["purchase_ts"].dt.to_period("M").astype(str).to_numpy()
    labels = frame["label_is_late"].to_numpy(dtype=int)
    rows = []
    for name in sorted(set(month)):
        mask = month == name
        y = labels[mask]
        if mask.sum() < min_rows or len(set(y)) < 2:
            continue
        metrics = rank_metrics(y, np.asarray(scores)[mask])
        prevalence = float(y.mean())
        rows.append(
            {
                "month": name,
                "n": int(mask.sum()),
                "late_rate": prevalence,
                **metrics,
                "lift": metrics["pr_auc"] / prevalence,
            }
        )
    columns = ["month", "n", "late_rate", "pr_auc", "roc_auc", "brier", "lift"]
    return pd.DataFrame(rows, columns=columns)
