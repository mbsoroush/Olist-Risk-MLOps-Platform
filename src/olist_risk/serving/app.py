"""The FastAPI application.

The HTTP layer is deliberately thin: validation (``schemas``), scoring (``predictor``), risk
levels and explanations (``risk``, ``explain``) and metrics (``metrics``) live elsewhere.
``create_app`` takes a loader function, so tests can serve a model without an MLflow server.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from olist_risk import __version__
from olist_risk.serving.metrics import ServiceMetrics
from olist_risk.serving.model_store import LoadedModel, load_champion
from olist_risk.serving.predictor import OrderInput, build_frame, missing_share, predict_orders
from olist_risk.serving.risk import LEVELS
from olist_risk.serving.schemas import (
    BatchRequest,
    BatchResponse,
    Prediction,
    PredictRequest,
)
from olist_risk.settings import Settings

logger = logging.getLogger("olist_risk.api")

REPORTED_METRICS = (
    "val_pr_auc",
    "val_roc_auc",
    "backtest_lift_mean",
    "backtest_lift_min",
    "test_pr_auc",
    "test_roc_auc",
    "test_prevalence",
    "test_gate_passed",
)


def create_app(
    loader: Callable[[], LoadedModel],
    metrics: ServiceMetrics | None = None,
) -> FastAPI:
    metrics = metrics or ServiceMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.load_error = None
        try:
            model = loader()
        except Exception as exc:
            app.state.load_error = f"{type(exc).__name__}: {exc}"
            logger.exception("could not load the model")
        else:
            app.state.model = model
            metrics.set_model(model.name, model.version, model.variant)
            logger.info("serving %s version %s", model.name, model.version)
        yield

    app = FastAPI(
        title="Olist late-delivery risk API",
        version=__version__,
        description="Estimates the probability that an order is delivered late, at checkout.",
        lifespan=lifespan,
    )
    app.state.metrics = metrics

    @app.middleware("http")
    async def instrument(request: Request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            metrics.observe_request(request.method, path, status, time.perf_counter() - started)

    def current_model(request: Request) -> LoadedModel:
        model = request.app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="no model is loaded")
        return model

    @app.get("/health")
    def health(request: Request):
        model = request.app.state.model
        body = {
            "status": "ok" if model else "degraded",
            "model_loaded": model is not None,
            "model_version": model.version if model else None,
            "error": request.app.state.load_error,
        }
        return JSONResponse(body, status_code=200 if model else 503)

    @app.get("/model-info")
    def model_info(request: Request):
        model = current_model(request)
        return {
            "model_name": model.name,
            "model_version": model.version,
            "alias": model.alias,
            "variant": model.variant,
            "run_id": model.run_id,
            "loaded_at": model.loaded_at,
            "feature_version": model.tags.get("feature_version"),
            "git_sha": model.tags.get("git_sha"),
            "risk_bands": {
                "medium": model.bands.medium,
                "high": model.bands.high,
                "derived": model.bands.derived,
            },
            "metrics": {k: model.metrics[k] for k in REPORTED_METRICS if k in model.metrics},
            "feature_columns": list(model.feature_columns),
        }

    @app.post("/predict", response_model=Prediction)
    def predict(body: PredictRequest, request: Request):
        model = current_model(request)
        orders = [OrderInput(body.order_id, body.features.model_dump())]
        results = predict_orders(model, orders)
        metrics.observe_predictions(results, missing_share(build_frame(orders)), model.version)
        return results[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, request: Request):
        model = current_model(request)
        orders = [OrderInput(item.order_id, item.features.model_dump()) for item in body.orders]
        results = predict_orders(model, orders)
        metrics.observe_predictions(results, missing_share(build_frame(orders)), model.version)
        by_level = dict.fromkeys(LEVELS, 0)
        for result in results:
            by_level[result["risk_level"]] += 1
        mean = sum(result["late_probability"] for result in results) / len(results)
        summary = {"count": len(results), "mean_probability": round(mean, 6)}
        return {"predictions": results, "summary": {**summary, "by_risk_level": by_level}}

    @app.get("/metrics")
    def prometheus_metrics():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def create_app_from_env() -> FastAPI:
    """Application factory for uvicorn: the champion model of the configured MLflow server."""
    settings = Settings.from_env()
    return create_app(lambda: load_champion(settings.mlflow_tracking_uri, settings.model_alias))
