"""Short explanations for a prediction. For linear models the contribution of every feature
to the score is exact, so the main drivers can be named; other models get the action only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from olist_risk.features import FEATURE_COLUMNS
from olist_risk.serving.risk import ACTIONS


def source_feature(output_name: str, features: tuple[str, ...] = FEATURE_COLUMNS) -> str | None:
    """Map a transformed column such as ``cat__category_toys`` back to ``category``."""
    name = output_name.split("__", 1)[-1]
    name = name.removeprefix("missingindicator_")
    for feature in sorted(features, key=len, reverse=True):
        if name == feature or name.startswith(f"{feature}_"):
            return feature
    return None


def linear_drivers(
    pipeline: Any, row: pd.DataFrame, values: dict[str, Any], top: int = 3
) -> list[dict[str, Any]]:
    """The features that push this order's score up the most (empty for non-linear models)."""
    estimator = pipeline[-1]
    if not hasattr(estimator, "coef_"):
        return []
    prep = pipeline[:-1]
    encoded = prep.transform(row)
    dense = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)
    contributions = dense[0] * np.ravel(estimator.coef_)

    totals: dict[str, float] = {}
    for name, contribution in zip(prep.get_feature_names_out(), contributions, strict=True):
        feature = source_feature(str(name))
        if feature is not None:
            totals[feature] = totals.get(feature, 0.0) + float(contribution)

    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    return [
        {"feature": feature, "contribution": round(value, 4), "value": values.get(feature)}
        for feature, value in ranked[:top]
        if value > 0
    ]


def explain(score: float, level: str, drivers: list[dict[str, Any]]) -> dict[str, Any]:
    """A one-sentence summary, the suggested action and the main drivers."""
    summary = f"Estimated {score:.1%} chance of a late delivery (risk: {level})."
    if drivers:
        names = ", ".join(driver["feature"] for driver in drivers)
        summary += f" Main drivers: {names}."
    return {"summary": summary, "suggested_action": ACTIONS[level], "drivers": drivers}
