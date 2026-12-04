"""Shared helpers for training tests: a synthetic feature table and a LightGBM stand-in."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier

from olist_risk.features import ALL_COLUMNS

STATES = ["SP", "RJ", "MG", "BA", "RS", "AM"]
CATEGORIES = ["bed_bath_table", "health_beauty", "sports_leisure", "computers", "toys", "unknown"]
PAYMENTS = ["credit_card", "boleto", "voucher", "debit_card"]


def make_feature_frame(
    n: int = 4000, seed: int = 0, start: str = "2017-01-01", freq: str = "h"
) -> pd.DataFrame:
    """A table with the real column contract and a learnable late-delivery signal."""
    rng = np.random.default_rng(seed)
    promised = rng.integers(5, 40, n).astype(float)
    distance = rng.gamma(2.0, 300.0, n)
    late_rate = rng.beta(1, 12, n)
    seller_state = rng.choice(STATES, n)
    logit = -1.2 - 0.12 * (promised - 15) + 0.0012 * distance + 4.0 * late_rate
    logit += np.where(seller_state == "AM", 1.0, 0.0)
    probability = 1 / (1 + np.exp(-logit))
    late = (rng.random(n) < probability).astype(int)

    order = np.arange(n)
    split = np.where(order < 0.6 * n, "train", np.where(order < 0.8 * n, "validation", "test"))
    frame = pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in order],
            "purchase_ts": pd.date_range(start, periods=n, freq=freq),
            "split": split,
            "label_is_late": late,
            "label_delay_days": np.where(late == 1, 3, -4),
            "promised_days": promised,
            "seller_handoff_days": rng.uniform(1, 8, n),
            "n_items": rng.integers(1, 4, n).astype(float),
            "n_sellers": np.ones(n),
            "items_price_total": rng.gamma(2.0, 60.0, n),
            "freight_total": rng.gamma(2.0, 10.0, n),
            "freight_ratio": rng.uniform(0.05, 0.6, n),
            "total_weight_g": rng.gamma(2.0, 800.0, n),
            "total_volume_cm3": rng.gamma(2.0, 5000.0, n),
            "distance_km": distance,
            "same_state": rng.integers(0, 2, n).astype(float),
            "purchase_hour": rng.integers(0, 24, n).astype(float),
            "purchase_dow": rng.integers(0, 7, n).astype(float),
            "purchase_month": rng.integers(1, 13, n).astype(float),
            "n_payments": rng.integers(1, 3, n).astype(float),
            "max_installments": rng.integers(1, 10, n).astype(float),
            "payment_value_total": rng.gamma(2.0, 70.0, n),
            "seller_hist_orders": rng.integers(0, 300, n).astype(float),
            "seller_orders_90d": rng.integers(0, 80, n).astype(float),
            "seller_late_rate_90d": late_rate,
            "seller_avg_delay_days_90d": rng.normal(-5, 4, n),
            "category": rng.choice(CATEGORIES, n),
            "seller_state": seller_state,
            "customer_state": rng.choice(STATES, n),
            "main_payment_type": rng.choice(PAYMENTS, n),
        }
    )
    # Realistic gaps: missing distance, no seller history, missing payment type.
    frame.loc[rng.random(n) < 0.05, "distance_km"] = np.nan
    cold = rng.random(n) < 0.08
    frame.loc[cold, ["seller_hist_orders", "seller_orders_90d"]] = 0.0
    frame.loc[cold, ["seller_late_rate_90d", "seller_avg_delay_days_90d"]] = np.nan
    frame.loc[rng.random(n) < 0.02, "main_payment_type"] = None
    return frame[list(ALL_COLUMNS)]


class _FakeClassifier(ClassifierMixin, BaseEstimator):
    """Stands in for lightgbm.LGBMClassifier using scikit-learn's histogram boosting."""

    def __init__(self, **params):
        self.params = params
        self._model = HistGradientBoostingClassifier(max_iter=60, random_state=0)
        self.fit_kwargs = {}
        self.best_iteration_ = None

    def fit(
        self, X, y, sample_weight=None, eval_set=None, categorical_feature=None, callbacks=None
    ):
        self.fit_kwargs = {
            "eval_set_shapes": [x.shape for x, _ in (eval_set or [])],
            "categorical_feature": categorical_feature,
            "callbacks": callbacks,
            "has_weights": sample_weight is not None,
            "n_rows": len(y),
        }
        self._model.fit(X, y, sample_weight=sample_weight)
        self.best_iteration_ = 60
        self.feature_importances_ = np.arange(X.shape[1], dtype=float)
        self.classes_ = self._model.classes_
        return self

    def predict_proba(self, X):
        return self._model.predict_proba(X)


class FakeLightGBM:
    """Module-like object with the two names the training code uses."""

    LGBMClassifier = _FakeClassifier

    @staticmethod
    def early_stopping(rounds, verbose=False):
        return ("early_stopping", rounds, verbose)
