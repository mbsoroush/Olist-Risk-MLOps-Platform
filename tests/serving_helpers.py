"""Shared helpers for serving tests: a fitted model wrapped like the registry would load it."""

import numpy as np
import pandas as pd

from olist_risk.features import FEATURE_COLUMNS
from olist_risk.serving.model_store import LoadedModel
from olist_risk.serving.risk import RiskBands
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import coerce_types, split_frames
from olist_risk.training.evaluate import choose_threshold_fbeta, compute_risk_bands
from olist_risk.training.models import fit_baseline, fit_lightgbm, predict_scores
from training_helpers import FakeLightGBM, make_feature_frame


def make_loaded_model(variant: str = "baseline", version: str = "7") -> LoadedModel:
    frames = split_frames(coerce_types(make_feature_frame(3000)))
    cfg = TrainConfig()
    if variant == "baseline":
        pipeline, _ = fit_baseline(frames.train, cfg)
    else:
        pipeline, _ = fit_lightgbm(frames.train, frames.valid, cfg, FakeLightGBM)
    scores = predict_scores(pipeline, frames.valid.X)
    threshold = choose_threshold_fbeta(frames.valid.y, scores, cfg.beta)
    bands = RiskBands(**compute_risk_bands(scores, threshold))
    return LoadedModel(
        pipeline=pipeline,
        name="olist-late-delivery-risk",
        version=version,
        alias="champion",
        run_id="run-123",
        variant=variant,
        bands=bands,
        metrics={"val_pr_auc": 0.16, "backtest_lift_mean": 2.0, "test_gate_passed": 1.0},
        tags={"feature_version": "v1", "git_sha": "abc1234"},
        loaded_at="2026-12-04T00:00:00+00:00",
    )


def order_payloads(n: int = 5) -> list[dict]:
    """Request bodies built from real-looking feature rows (gaps become null, like JSON)."""
    frame = split_frames(coerce_types(make_feature_frame(3000))).test.X.head(n)
    payloads = []
    for position, record in enumerate(frame.to_dict("records")):
        features = {
            name: (None if pd.isna(record[name]) else record[name]) for name in FEATURE_COLUMNS
        }
        features = {
            name: (value.item() if isinstance(value, np.generic) else value)
            for name, value in features.items()
        }
        payloads.append({"order_id": f"order-{position}", "features": features})
    return payloads
