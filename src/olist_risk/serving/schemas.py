"""Request and response models. The input fields are generated from the feature contract in
``olist_risk.features``, so the API can never drift from what the model was trained on."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from olist_risk.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

_FIELDS: dict[str, tuple] = {
    name: (float | None, Field(default=None, description="numeric feature"))
    for name in NUMERIC_FEATURES
}
_FIELDS.update(
    {
        name: (str | None, Field(default=None, description="categorical feature"))
        for name in CATEGORICAL_FEATURES
    }
)

OrderFeatures = create_model(  # type: ignore[call-overload]
    "OrderFeatures",
    __config__=ConfigDict(extra="forbid"),
    __doc__="The 25 checkout-time features. Every one is optional: gaps are imputed.",
    **_FIELDS,
)

EXAMPLE_ORDER = {
    "order_id": "demo-0001",
    "features": {
        "promised_days": 21,
        "seller_handoff_days": 3.5,
        "n_items": 1,
        "n_sellers": 1,
        "items_price_total": 89.9,
        "freight_total": 21.4,
        "freight_ratio": 0.19,
        "total_weight_g": 1200,
        "total_volume_cm3": 8000,
        "distance_km": 540,
        "same_state": 0,
        "purchase_hour": 14,
        "purchase_dow": 2,
        "purchase_month": 5,
        "n_payments": 1,
        "max_installments": 3,
        "payment_value_total": 111.3,
        "seller_hist_orders": 240,
        "seller_orders_90d": 60,
        "seller_late_rate_90d": 0.05,
        "seller_avg_delay_days_90d": -6.5,
        "category": "health_beauty",
        "seller_state": "SP",
        "customer_state": "RJ",
        "main_payment_type": "credit_card",
    },
}


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_ORDER})

    order_id: str = Field(min_length=1, max_length=64)
    features: OrderFeatures  # type: ignore[valid-type]


class BatchRequest(BaseModel):
    orders: list[PredictRequest] = Field(min_length=1, max_length=1000)


class Driver(BaseModel):
    feature: str
    contribution: float
    value: float | str | None = None


class Explanation(BaseModel):
    summary: str
    suggested_action: str
    drivers: list[Driver] = Field(default_factory=list)


class Prediction(BaseModel):
    order_id: str
    late_probability: float
    risk_level: Literal["low", "medium", "high"]
    model_name: str
    model_version: str
    explanation: Explanation


class BatchSummary(BaseModel):
    count: int
    mean_probability: float
    by_risk_level: dict[str, int]


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    summary: BatchSummary
