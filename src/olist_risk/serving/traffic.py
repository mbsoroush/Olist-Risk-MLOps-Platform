"""A traffic simulator: replays real orders against the API so the dashboards have data, and can
shift the inputs (``drift``) to show what drift looks like. Stdlib only."""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from olist_risk.features import FEATURE_COLUMNS, NUMERIC_FEATURES
from olist_risk.serving.smoke import SmokeError, build_payload

# Features that a drifted order shifts; gaps are drawn from the others so the shift stays visible.
SHIFTED = ("distance_km", "freight_total", "promised_days", "seller_late_rate_90d")


@dataclass
class TrafficSummary:
    sent: int = 0
    ok: int = 0
    errors: int = 0
    by_risk_level: dict[str, int] = field(default_factory=dict)
    mean_probability: float = 0.0
    seconds: float = 0.0

    @property
    def high_share(self) -> float:
        return self.by_risk_level.get("high", 0) / self.ok if self.ok else 0.0


def fetch_orders(conn: Any, count: int, split: str = "test") -> list[dict[str, Any]]:
    """Random orders of one split of the feature table, as /predict request bodies."""
    columns = ", ".join(("order_id", *FEATURE_COLUMNS))
    sql = (
        f"SELECT {columns} FROM features.order_features "
        f"WHERE split = %s ORDER BY random() LIMIT {int(count)}"
    )
    with conn.cursor() as cur:
        cur.execute(sql, (split,))
        names = [column.name for column in cur.description]
        rows = cur.fetchall()
    if not rows:
        raise SmokeError(f"no orders in split {split!r}; run `make features`")
    return [build_payload(dict(zip(names, row, strict=True))) for row in rows]


def drift_payload(payload: dict[str, Any], rng: random.Random, strength: float) -> dict[str, Any]:
    """With probability ``strength``, make an order look like a harder one: farther away, dearer
    freight, a tighter promise, a flaky seller, and a few missing inputs."""
    if strength <= 0 or rng.random() >= strength:
        return payload
    features = dict(payload["features"])
    if features.get("distance_km") is not None:
        features["distance_km"] = features["distance_km"] * 3
    if features.get("freight_total") is not None:
        features["freight_total"] = features["freight_total"] * 2
    if features.get("promised_days") is not None:
        features["promised_days"] = max(1.0, round(features["promised_days"] * 0.6))
    late_rate = features.get("seller_late_rate_90d") or 0.05
    features["seller_late_rate_90d"] = min(1.0, late_rate + 0.3)
    candidates = [name for name in NUMERIC_FEATURES if name not in SHIFTED]
    for name in rng.sample(candidates, 3):
        features[name] = None
    return {**payload, "features": features}


def _post(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any] | None]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception as exc:
        raise SmokeError(f"POST {url} failed: {exc}") from exc


def run_traffic(
    base_url: str,
    payloads: Sequence[dict[str, Any]],
    rate: float = 5.0,
    drift: float = 0.0,
    seed: int = 0,
    sleep: Callable[[float], None] = time.sleep,
    timeout: float = 10.0,
) -> TrafficSummary:
    """Send the orders one by one at about ``rate`` requests per second."""
    rng = random.Random(seed)
    url = f"{base_url.rstrip('/')}/predict"
    summary = TrafficSummary()
    total = 0.0
    started = time.perf_counter()
    for payload in payloads:
        status, body = _post(url, drift_payload(payload, rng, drift), timeout)
        summary.sent += 1
        if status == 200 and body is not None:
            summary.ok += 1
            level = body["risk_level"]
            summary.by_risk_level[level] = summary.by_risk_level.get(level, 0) + 1
            total += float(body["late_probability"])
        else:
            summary.errors += 1
        if rate > 0:
            sleep(1.0 / rate)
    summary.seconds = time.perf_counter() - started
    summary.mean_probability = total / summary.ok if summary.ok else 0.0
    return summary
