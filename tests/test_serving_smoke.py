import json
import math
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from olist_risk.features import FEATURE_COLUMNS
from olist_risk.serving.smoke import (
    SmokeError,
    build_payload,
    fetch_sample_payload,
    run_smoke_test,
)

PAYLOAD = {"order_id": "o-1", "features": {"promised_days": 20.0}}
GOOD = {
    ("GET", "/health"): (200, {"status": "ok", "model_loaded": True, "model_version": "7"}),
    ("GET", "/model-info"): (
        200,
        {"model_version": "7", "risk_bands": {"medium": 0.1, "high": 0.2}},
    ),
    ("POST", "/predict"): (
        200,
        {
            "order_id": "o-1",
            "late_probability": 0.12,
            "risk_level": "medium",
            "model_version": "7",
            "explanation": {"suggested_action": "Monitor the order."},
        },
    ),
    ("GET", "/metrics"): (
        200,
        "olist_http_requests_total olist_predictions_total olist_prediction_risk_total",
    ),
}


def _serve(routes):
    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            status, body = routes.get((self.command, self.path), (404, {"detail": "nope"}))
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _run(overrides=None):
    routes = {**GOOD, **(overrides or {})}
    server, url = _serve(routes)
    try:
        return run_smoke_test(url, PAYLOAD, timeout=3)
    finally:
        server.shutdown()
        server.server_close()


def test_a_healthy_service_passes_every_check():
    result = _run()
    assert result.model_version == "7"
    assert result.order_id == "o-1"
    assert result.risk_level == "medium"
    assert result.late_probability == pytest.approx(0.12)
    assert len(result.checks) == 4


def test_a_service_without_a_model_fails_the_health_check():
    with pytest.raises(SmokeError, match="/health"):
        _run({("GET", "/health"): (503, {"status": "degraded", "model_loaded": False})})


def test_probabilities_outside_zero_and_one_are_rejected():
    bad = {**GOOD[("POST", "/predict")][1], "late_probability": 1.5}
    with pytest.raises(SmokeError, match="probability"):
        _run({("POST", "/predict"): (200, bad)})


def test_an_unknown_risk_level_is_rejected():
    bad = {**GOOD[("POST", "/predict")][1], "risk_level": "extreme"}
    with pytest.raises(SmokeError, match="risk level"):
        _run({("POST", "/predict"): (200, bad)})


def test_a_prediction_for_another_order_or_model_version_is_rejected():
    other_order = {**GOOD[("POST", "/predict")][1], "order_id": "someone-else"}
    with pytest.raises(SmokeError, match="order_id"):
        _run({("POST", "/predict"): (200, other_order)})
    other_version = {**GOOD[("POST", "/predict")][1], "model_version": "8"}
    with pytest.raises(SmokeError, match="version"):
        _run({("POST", "/predict"): (200, other_version)})


def test_a_prediction_without_a_suggested_action_is_rejected():
    bad = {**GOOD[("POST", "/predict")][1], "explanation": {}}
    with pytest.raises(SmokeError, match="action"):
        _run({("POST", "/predict"): (200, bad)})


def test_missing_prometheus_metrics_are_reported_by_name():
    with pytest.raises(SmokeError, match="olist_predictions_total"):
        _run({("GET", "/metrics"): (200, "olist_http_requests_total only")})


def test_invalid_risk_bands_in_model_info_are_rejected():
    bad = {"model_version": "7", "risk_bands": {"medium": 0.3, "high": 0.2}}
    with pytest.raises(SmokeError, match="risk bands"):
        _run({("GET", "/model-info"): (200, bad)})


def test_an_unreachable_service_gives_a_clear_error():
    with pytest.raises(SmokeError, match="failed"):
        run_smoke_test("http://127.0.0.1:1", PAYLOAD, timeout=0.5)


def test_payloads_are_clean_json_with_only_the_feature_columns():
    row = {name: Decimal("1.5") for name in FEATURE_COLUMNS}
    row.update({"order_id": 42, "label_is_late": 1, "distance_km": math.nan, "category": None})
    payload = build_payload(row)
    assert payload["order_id"] == "42"
    assert list(payload["features"]) == list(FEATURE_COLUMNS)
    assert payload["features"]["distance_km"] is None
    assert payload["features"]["category"] is None
    assert payload["features"]["promised_days"] == 1.5
    json.dumps(payload)


class _Column:
    def __init__(self, name):
        self.name = name


class _Cursor:
    def __init__(self, rows):
        self.rows = rows
        self.description = [_Column(n) for n in ("order_id", *FEATURE_COLUMNS)]
        self.sql = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql):
        self.sql = sql

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _Connection:
    def __init__(self, rows):
        self.cur = _Cursor(rows)

    def cursor(self):
        return self.cur


def test_the_sample_order_comes_from_the_feature_table():
    row = ("o-9", *[1.0] * len(FEATURE_COLUMNS))
    conn = _Connection([row])
    payload = fetch_sample_payload(conn)
    assert payload["order_id"] == "o-9"
    assert "FROM features.order_features" in conn.cur.sql
    assert "ORDER BY purchase_ts DESC LIMIT 1" in conn.cur.sql


def test_an_empty_feature_table_is_reported():
    with pytest.raises(SmokeError, match="make features"):
        fetch_sample_payload(_Connection([]))
