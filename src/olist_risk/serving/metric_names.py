"""Names of the metrics the API exposes. One place, so the dashboard and the alert rules can be
checked against exactly what the service publishes. Stdlib only."""

from __future__ import annotations

HTTP_REQUESTS = "olist_http_requests_total"
HTTP_ERRORS = "olist_http_errors_total"
HTTP_LATENCY = "olist_http_request_duration_seconds"
PREDICTIONS = "olist_predictions_total"
RISK = "olist_prediction_risk_total"
SCORE = "olist_prediction_score"
MISSING = "olist_input_missing_share"
MODEL_INFO = "olist_model_info"

COUNTERS = (HTTP_REQUESTS, HTTP_ERRORS, PREDICTIONS, RISK)
HISTOGRAMS = (HTTP_LATENCY, SCORE, MISSING)
GAUGES = (MODEL_INFO,)
HISTOGRAM_SUFFIXES = ("_bucket", "_sum", "_count")


def exposed_series() -> set[str]:
    """Every series name a query may legitimately use."""
    series = set(COUNTERS) | set(GAUGES)
    for name in HISTOGRAMS:
        series.update(name + suffix for suffix in HISTOGRAM_SUFFIXES)
    return series
