"""Scoring orders with a loaded model. Pandas and scikit-learn only: no web framework, so the
same code serves the API, the batch endpoint and the tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from olist_risk.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from olist_risk.serving.explain import explain, linear_drivers
from olist_risk.serving.model_store import LoadedModel
from olist_risk.serving.risk import risk_level


@dataclass(frozen=True)
class OrderInput:
    order_id: str
    features: dict[str, Any]


def build_frame(orders: Sequence[OrderInput]) -> pd.DataFrame:
    """One row per order with exactly the model's input columns; gaps become NaN."""
    rows = [{name: order.features.get(name) for name in FEATURE_COLUMNS} for order in orders]
    frame = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in CATEGORICAL_FEATURES:
        series = frame[column].astype(object)
        frame[column] = series.where(series.notna(), np.nan)
    return frame


def missing_share(frame: pd.DataFrame) -> list[float]:
    """Per row, the share of the model's input features that were not provided."""
    return [float(value) for value in frame.isna().mean(axis=1)]


def predict_orders(model: LoadedModel, orders: Sequence[OrderInput]) -> list[dict[str, Any]]:
    """Score orders and explain each score."""
    frame = build_frame(orders)
    scores = np.asarray(model.pipeline.predict_proba(frame)[:, 1], dtype=float)
    results = []
    for position, order in enumerate(orders):
        score = float(scores[position])
        level = risk_level(score, model.bands)
        drivers = linear_drivers(model.pipeline, frame.iloc[[position]], order.features)
        results.append(
            {
                "order_id": order.order_id,
                "late_probability": round(score, 6),
                "risk_level": level,
                "model_name": model.name,
                "model_version": model.version,
                "explanation": explain(score, level, drivers),
            }
        )
    return results
