"""The feature contract: which columns exist, what they are for, and what must never leak.

This module is the single source of truth for the feature table (``features.order_features``).
The SQL that builds it, the tests, and (in later parts) training and the API all import these
lists, so training and serving cannot drift apart.

Decision time is the order's purchase timestamp: a feature may only use information that is
known when the customer checks out. Anything produced later (approval, carrier hand-off,
delivery, reviews) is leakage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

IDENTIFIER_COLUMNS = ("order_id",)
META_COLUMNS = ("purchase_ts", "split")
LABEL_COLUMNS = ("label_is_late", "label_delay_days")
TARGET = "label_is_late"

NUMERIC_FEATURES = (
    "promised_days",
    "seller_handoff_days",
    "n_items",
    "n_sellers",
    "items_price_total",
    "freight_total",
    "freight_ratio",
    "total_weight_g",
    "total_volume_cm3",
    "distance_km",
    "same_state",
    "purchase_hour",
    "purchase_dow",
    "purchase_month",
    "n_payments",
    "max_installments",
    "payment_value_total",
    "seller_hist_orders",
    "seller_orders_90d",
    "seller_late_rate_90d",
    "seller_avg_delay_days_90d",
)
CATEGORICAL_FEATURES = (
    "category",
    "seller_state",
    "customer_state",
    "main_payment_type",
)
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ALL_COLUMNS = IDENTIFIER_COLUMNS + META_COLUMNS + LABEL_COLUMNS + FEATURE_COLUMNS

SPLITS = ("train", "validation", "test")
# Orders are split by purchase date (never randomly): seller history and seasonality make a
# random split too optimistic. These dates must match the CASE expression in the SQL.
SPLIT_BOUNDARIES = ("2018-04-01", "2018-06-01")

# Column names that must never be used as model inputs.
FORBIDDEN_FEATURE_PATTERNS = (
    r"^label_",
    r"review",
    r"approved",
    r"carrier",
    r"delivered_customer",
    r"status",
    r"_ts$",
    r"^split$",
    r"^order_id$",
)


class LeakageError(ValueError):
    """A column that is not allowed as a model input was selected."""


def assert_no_leakage(columns: Iterable[str]) -> None:
    """Raise ``LeakageError`` if any selected input column is forbidden or undeclared."""
    declared = set(FEATURE_COLUMNS)
    for column in columns:
        for pattern in FORBIDDEN_FEATURE_PATTERNS:
            if re.search(pattern, column):
                raise LeakageError(f"{column!r} must not be used as a feature ({pattern!r})")
        if column not in declared:
            raise LeakageError(f"{column!r} is not a declared feature")
