"""Fitting the models. Every model is a scikit-learn Pipeline: raw feature frame in,
probability of lateness out, so serving needs no extra preprocessing code."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from olist_risk.training.config import TrainConfig
from olist_risk.training.data import SplitData
from olist_risk.training.preprocess import baseline_preprocessor, gbm_preprocessor
from olist_risk.training.variants import VARIANTS, Variant

LOGREG_PARAMS = {"C": 1.0, "max_iter": 1000}


def resolve_variant(variant: Variant | str) -> Variant:
    if isinstance(variant, Variant):
        return variant
    if variant not in VARIANTS:
        raise ValueError(f"unknown model kind {variant!r} (known: {', '.join(VARIANTS)})")
    return VARIANTS[variant]


def predict_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Probability of the positive class (late delivery)."""
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def prepare_training(variant: Variant, train: SplitData) -> tuple[SplitData, np.ndarray | None]:
    """Apply the variant's choice of training rows and its recency weights."""
    data = train
    if variant.train_since:
        data = train.subset(train.purchase_ts >= np.datetime64(variant.train_since))
    weights = None
    if variant.halflife_days:
        age_days = (data.purchase_ts.max() - data.purchase_ts) / np.timedelta64(1, "D")
        weights = 0.5 ** (age_days / variant.halflife_days)
    return data, weights


def fit_baseline(
    train: SplitData,
    cfg: TrainConfig,
    variant: Variant | str = "baseline",
    weights: np.ndarray | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    variant = resolve_variant(variant)
    params = {**LOGREG_PARAMS, "random_state": cfg.seed}
    model = Pipeline(
        [
            ("prep", baseline_preprocessor(variant.features())),
            ("model", LogisticRegression(**params)),
        ]
    )
    fit_params = {} if weights is None else {"model__sample_weight": weights}
    model.fit(train.X, train.y, **fit_params)
    return model, {f"lr_{key}": value for key, value in params.items()}


def fit_lightgbm(
    train: SplitData,
    valid: SplitData | None,
    cfg: TrainConfig,
    lightgbm_module: Any = None,
    variant: Variant | str = "lightgbm",
    weights: np.ndarray | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """LightGBM. With a validation split it stops early on it (the test split is never used);
    without one (rolling backtests) it trains a fixed number of trees.

    ``lightgbm_module`` lets tests inject a stand-in; by default the real library is used.
    """
    if lightgbm_module is None:
        import lightgbm as lightgbm_module

    variant = resolve_variant(variant)
    prep = gbm_preprocessor(variant.features())
    X_train = prep.fit_transform(train.X)

    params = {**cfg.lgbm_params, **variant.lgbm_overrides, "random_state": cfg.seed}
    fit_kwargs: dict[str, Any] = {"categorical_feature": list(variant.categorical_features)}
    if weights is not None:
        fit_kwargs["sample_weight"] = weights
    if valid is not None:
        fit_kwargs["eval_set"] = [(prep.transform(valid.X), valid.y)]
        fit_kwargs["callbacks"] = [
            lightgbm_module.early_stopping(cfg.early_stopping_rounds, verbose=False)
        ]
    else:
        params["n_estimators"] = cfg.backtest_trees

    classifier = lightgbm_module.LGBMClassifier(**params)
    classifier.fit(X_train, train.y, **fit_kwargs)
    info: dict[str, Any] = {f"lgbm_{key}": value for key, value in params.items()}
    info["lgbm_early_stopping_rounds"] = cfg.early_stopping_rounds if valid is not None else None
    info["lgbm_best_iteration"] = getattr(classifier, "best_iteration_", None)
    return Pipeline([("prep", prep), ("model", classifier)]), info


def fit_model(
    variant: Variant | str,
    train: SplitData,
    valid: SplitData | None,
    cfg: TrainConfig,
    lightgbm_module: Any = None,
    weights: np.ndarray | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    variant = resolve_variant(variant)
    if variant.algorithm == "logreg":
        return fit_baseline(train, cfg, variant, weights)
    return fit_lightgbm(train, valid, cfg, lightgbm_module, variant, weights)


def feature_importance(model: Pipeline, top: int = 20) -> list[tuple[str, float]]:
    """Top features by absolute coefficient (linear) or importance (trees)."""
    estimator = model[-1]
    names = list(model[:-1].get_feature_names_out())
    if hasattr(estimator, "coef_"):
        values = np.abs(np.ravel(estimator.coef_))
    elif hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    else:
        return []
    order = np.argsort(-values)[:top]
    return [(str(names[i]), float(values[i])) for i in order]
