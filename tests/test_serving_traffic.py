import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from olist_risk.features import FEATURE_COLUMNS
from olist_risk.serving.smoke import SmokeError
from olist_risk.serving.traffic import (
    TrafficSummary,
    drift_payload,
    fetch_orders,
    run_traffic,
)


def _payload(order_id="o-1", **features):
    base = dict.fromkeys(FEATURE_COLUMNS)
    base.update(
        {
            "distance_km": 100.0,
            "freight_total": 10.0,
            "promised_days": 20.0,
            "seller_late_rate_90d": 0.05,
            "n_items": 1.0,
            "n_sellers": 1.0,
            "freight_ratio": 0.1,
        }
    )
    base.update(features)
    return {"order_id": order_id, "features": base}


def test_without_drift_orders_are_sent_unchanged():
    payload = _payload()
    rng = random.Random(0)
    assert drift_payload(payload, rng, 0.0) is payload


def test_drift_makes_an_order_look_harder_and_leaves_some_gaps():
    payload = _payload()
    shifted = drift_payload(payload, random.Random(1), 1.0)
    old, new = payload["features"], shifted["features"]
    assert shifted["order_id"] == payload["order_id"]
    assert new["distance_km"] == old["distance_km"] * 3
    assert new["freight_total"] == old["freight_total"] * 2
    assert new["promised_days"] < old["promised_days"]
    assert new["seller_late_rate_90d"] == pytest.approx(0.35)
    assert sum(value is None for value in new.values()) > sum(v is None for v in old.values())
    assert old["distance_km"] == 100.0  # the original is untouched


def test_drift_is_reproducible_and_applies_to_a_share_of_the_orders():
    payloads = [_payload(f"o-{i}") for i in range(400)]
    first = [drift_payload(p, random.Random(5), 0.5) for p in payloads[:1]]
    second = [drift_payload(p, random.Random(5), 0.5) for p in payloads[:1]]
    assert first == second
    rng = random.Random(7)
    shifted = sum(drift_payload(p, rng, 0.3) is not p for p in payloads)
    assert 80 < shifted < 160


def test_missing_values_do_not_break_the_shift():
    payload = _payload(distance_km=None, freight_total=None, promised_days=None)
    shifted = drift_payload(payload, random.Random(2), 1.0)
    assert shifted["features"]["distance_km"] is None
    assert shifted["features"]["seller_late_rate_90d"] == pytest.approx(0.35)


def _server(responses):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            seen.append(json.loads(self.rfile.read(length)))
            status, body = responses[(len(seen) - 1) % len(responses)]
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", seen


def _ok(level, probability):
    return 200, {"risk_level": level, "late_probability": probability}


def test_traffic_counts_orders_risk_levels_and_the_mean_probability():
    server, url, seen = _server([_ok("low", 0.02), _ok("high", 0.30), _ok("high", 0.10)])
    try:
        pauses = []
        payloads = [_payload(f"o-{i}") for i in range(3)]
        summary = run_traffic(url, payloads, rate=4, sleep=pauses.append)
    finally:
        server.shutdown()
        server.server_close()
    assert (summary.sent, summary.ok, summary.errors) == (3, 3, 0)
    assert summary.by_risk_level == {"low": 1, "high": 2}
    assert summary.mean_probability == pytest.approx(0.14)
    assert summary.high_share == pytest.approx(2 / 3)
    assert pauses == [0.25, 0.25, 0.25]
    assert [item["order_id"] for item in seen] == ["o-0", "o-1", "o-2"]


def test_failed_requests_are_counted_as_errors():
    server, url, _ = _server([_ok("low", 0.01), (422, {"detail": "bad"})])
    try:
        summary = run_traffic(url, [_payload(f"o-{i}") for i in range(4)], rate=0, sleep=None)
    finally:
        server.shutdown()
        server.server_close()
    assert (summary.sent, summary.ok, summary.errors) == (4, 2, 2)


def test_drift_is_applied_to_what_is_sent():
    server, url, seen = _server([_ok("high", 0.4)])
    try:
        run_traffic(url, [_payload()], rate=0, drift=1.0, seed=3, sleep=None)
    finally:
        server.shutdown()
        server.server_close()
    assert seen[0]["features"]["distance_km"] == 300.0


def test_an_unreachable_api_is_reported_clearly():
    with pytest.raises(SmokeError, match="failed"):
        run_traffic("http://127.0.0.1:1", [_payload()], rate=0, sleep=None, timeout=0.5)


def test_an_empty_summary_has_no_high_share():
    assert TrafficSummary().high_share == 0.0


class _Column:
    def __init__(self, name):
        self.name = name


class _Cursor:
    def __init__(self, rows):
        self.rows = rows
        self.description = [_Column(n) for n in ("order_id", *FEATURE_COLUMNS)]
        self.executed = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.executed = (sql, params)

    def fetchall(self):
        return self.rows


class _Connection:
    def __init__(self, rows):
        self.cur = _Cursor(rows)

    def cursor(self):
        return self.cur


def test_orders_come_from_the_requested_split_of_the_feature_table():
    rows = [(f"o-{i}", *[1.0] * len(FEATURE_COLUMNS)) for i in range(3)]
    conn = _Connection(rows)
    payloads = fetch_orders(conn, 3, split="test")
    assert [p["order_id"] for p in payloads] == ["o-0", "o-1", "o-2"]
    sql, params = conn.cur.executed
    assert "FROM features.order_features" in sql
    assert "ORDER BY random() LIMIT 3" in sql
    assert params == ("test",)


def test_an_empty_split_is_reported():
    with pytest.raises(SmokeError, match="make features"):
        fetch_orders(_Connection([]), 5)
