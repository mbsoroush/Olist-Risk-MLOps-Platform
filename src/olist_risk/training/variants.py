"""Named model variants: which features, which algorithm, how the training data is chosen.

A variant is plain data (stdlib only), so experiments are easy to list, log and compare.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from olist_risk.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

CALENDAR_FEATURES = ("purchase_hour", "purchase_dow", "purchase_month")
SELLER_HISTORY_FEATURES = (
    "seller_hist_orders",
    "seller_orders_90d",
    "seller_late_rate_90d",
    "seller_avg_delay_days_90d",
)
ALGORITHMS = ("logreg", "lightgbm")

# Shallower trees, bigger leaves and stronger shrinkage: less room to memorise one period.
REGULARIZED_LGBM = {
    "num_leaves": 7,
    "min_child_samples": 300,
    "colsample_bytree": 0.6,
    "reg_lambda": 20.0,
}


@dataclass(frozen=True)
class Variant:
    name: str
    algorithm: str
    description: str = ""
    drop: tuple[str, ...] = ()
    keep_only: tuple[str, ...] | None = None
    train_since: str | None = None  # ISO date: older orders are not used for fitting
    halflife_days: float | None = None  # recency weighting: weight halves every N days
    lgbm_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {self.algorithm!r}")
        named = set(self.drop) | set(self.keep_only or ())
        unknown = named - set(FEATURE_COLUMNS)
        if unknown:
            raise ValueError(f"unknown feature names: {sorted(unknown)}")
        if not self.features():
            raise ValueError("a variant needs at least one feature")
        if self.halflife_days is not None and self.halflife_days <= 0:
            raise ValueError("halflife_days must be positive")

    def features(self) -> tuple[str, ...]:
        base = FEATURE_COLUMNS if self.keep_only is None else self.keep_only
        return tuple(feature for feature in base if feature not in self.drop)

    @property
    def numeric_features(self) -> tuple[str, ...]:
        return tuple(f for f in self.features() if f in NUMERIC_FEATURES)

    @property
    def categorical_features(self) -> tuple[str, ...]:
        return tuple(f for f in self.features() if f in CATEGORICAL_FEATURES)


_VARIANT_LIST = (
    Variant("baseline", "logreg", "Logistic regression on all features (the reference)"),
    Variant("lightgbm", "lightgbm", "LightGBM on all features"),
    Variant(
        "baseline_no_calendar",
        "logreg",
        "Logistic regression without hour, weekday and month",
        drop=CALENDAR_FEATURES,
    ),
    Variant(
        "baseline_no_history",
        "logreg",
        "Logistic regression without calendar and seller-history features",
        drop=CALENDAR_FEATURES + SELLER_HISTORY_FEATURES,
    ),
    Variant(
        "promised_days_only",
        "logreg",
        "Trivial benchmark: only the promised delivery time",
        keep_only=("promised_days",),
    ),
    Variant(
        "lightgbm_regularized",
        "lightgbm",
        "Regularised LightGBM without calendar features",
        drop=CALENDAR_FEATURES,
        lgbm_overrides=REGULARIZED_LGBM,
    ),
    Variant(
        "lightgbm_decay",
        "lightgbm",
        "Regularised LightGBM, recent orders weigh more (half-life 120 days)",
        drop=CALENDAR_FEATURES,
        halflife_days=120.0,
        lgbm_overrides=REGULARIZED_LGBM,
    ),
    Variant(
        "lightgbm_recent",
        "lightgbm",
        "Regularised LightGBM trained only on orders since 2017-07-01",
        drop=CALENDAR_FEATURES,
        train_since="2017-07-01",
        lgbm_overrides=REGULARIZED_LGBM,
    ),
)
VARIANTS: dict[str, Variant] = {variant.name: variant for variant in _VARIANT_LIST}
