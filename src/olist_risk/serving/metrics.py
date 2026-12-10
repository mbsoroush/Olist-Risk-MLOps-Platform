"""Prometheus metrics of the service (each app gets its own registry)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from olist_risk.serving.risk import LEVELS

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
SCORE_BUCKETS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0)
MISSING_BUCKETS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


class ServiceMetrics:
    """Request, error, latency and prediction metrics, plus model and input-quality gauges."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "olist_http_requests_total",
            "HTTP requests by method, route and status code.",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.errors = Counter(
            "olist_http_errors_total",
            "HTTP responses with status 400 or above.",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "olist_http_request_duration_seconds",
            "Request duration in seconds.",
            ["method", "path"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "olist_predictions_total",
            "Orders scored, by model version.",
            ["model_version"],
            registry=self.registry,
        )
        self.risk = Counter(
            "olist_prediction_risk_total",
            "Orders scored, by risk level.",
            ["risk_level"],
            registry=self.registry,
        )
        self.score = Histogram(
            "olist_prediction_score",
            "Distribution of predicted late-delivery probabilities.",
            buckets=SCORE_BUCKETS,
            registry=self.registry,
        )
        self.missing = Histogram(
            "olist_input_missing_share",
            "Share of the model's input features missing in a request (data quality).",
            buckets=MISSING_BUCKETS,
            registry=self.registry,
        )
        self.model_info = Gauge(
            "olist_model_info",
            "The model being served (value is always 1).",
            ["model_name", "model_version", "variant"],
            registry=self.registry,
        )
        for level in LEVELS:
            self.risk.labels(level).inc(0)  # show every level from the start

    def observe_request(self, method: str, path: str, status: int, seconds: float) -> None:
        self.requests.labels(method, path, str(status)).inc()
        if status >= 400:
            self.errors.labels(method, path, str(status)).inc()
        self.latency.labels(method, path).observe(seconds)

    def observe_predictions(
        self,
        results: Sequence[dict[str, Any]],
        missing_shares: Sequence[float],
        model_version: str,
    ) -> None:
        for result, share in zip(results, missing_shares, strict=True):
            self.predictions.labels(model_version).inc()
            self.risk.labels(result["risk_level"]).inc()
            self.score.observe(result["late_probability"])
            self.missing.observe(share)

    def set_model(self, name: str, version: str, variant: str) -> None:
        self.model_info.clear()
        self.model_info.labels(name, version, variant).set(1)
