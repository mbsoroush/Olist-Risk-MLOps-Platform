"""A smoke test for a running service: stdlib only, so Airflow and the CLI can both use it."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from olist_risk.features import FEATURE_COLUMNS
from olist_risk.serving.risk import LEVELS
from olist_risk.training.config import TrainingError


class SmokeError(TrainingError):
    """The service does not behave as promised."""


@dataclass(frozen=True)
class SmokeResult:
    model_version: str
    order_id: str
    late_probability: float
    risk_level: str
    checks: tuple[str, ...]


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def build_payload(row: dict[str, Any]) -> dict[str, Any]:
    """A /predict request from a feature-table row (extra columns are ignored)."""
    features = {name: _clean(row.get(name)) for name in FEATURE_COLUMNS}
    return {"order_id": str(row["order_id"]), "features": features}


def fetch_sample_payload(conn: Any) -> dict[str, Any]:
    """The most recent order of the feature table, as a /predict request."""
    columns = ", ".join(("order_id", *FEATURE_COLUMNS))
    sql = f"SELECT {columns} FROM features.order_features ORDER BY purchase_ts DESC LIMIT 1"
    with conn.cursor() as cur:
        cur.execute(sql)
        names = [column.name for column in cur.description]
        row = cur.fetchone()
    if row is None:
        raise SmokeError("features.order_features is empty; run `make features`")
    return build_payload(dict(zip(names, row, strict=True)))


def _call(method: str, url: str, payload: dict | None = None, timeout: float = 10.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except Exception as exc:
        raise SmokeError(f"{method} {url} failed: {exc}") from exc


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeError(message)


def run_smoke_test(base_url: str, payload: dict[str, Any], timeout: float = 10.0) -> SmokeResult:
    """Call /health, /model-info, /predict and /metrics and check the answers make sense."""
    base = base_url.rstrip("/")
    checks: list[str] = []

    status, body = _call("GET", f"{base}/health", timeout=timeout)
    health = json.loads(body or b"{}")
    _require(status == 200 and health.get("model_loaded") is True, f"/health: {status} {health}")
    checks.append("health: model loaded")

    status, body = _call("GET", f"{base}/model-info", timeout=timeout)
    _require(status == 200, f"/model-info returned {status}")
    info = json.loads(body)
    bands = info.get("risk_bands") or {}
    _require("model_version" in info, "/model-info has no model_version")
    _require(0 <= bands.get("medium", -1) <= bands.get("high", -1) <= 1, f"bad risk bands {bands}")
    checks.append(f"model-info: version {info['model_version']}")

    status, body = _call("POST", f"{base}/predict", payload, timeout=timeout)
    _require(status == 200, f"/predict returned {status}: {body[:200]!r}")
    prediction = json.loads(body)
    probability = prediction.get("late_probability")
    _require(
        isinstance(probability, int | float) and 0.0 <= probability <= 1.0,
        f"probability out of range: {probability}",
    )
    _require(prediction.get("risk_level") in LEVELS, f"bad risk level: {prediction}")
    _require(prediction.get("order_id") == payload["order_id"], "order_id was not echoed")
    _require(prediction.get("model_version") == info["model_version"], "model version mismatch")
    _require(bool(prediction.get("explanation", {}).get("suggested_action")), "no action text")
    checks.append(f"predict: {probability:.4f} ({prediction['risk_level']})")

    status, body = _call("GET", f"{base}/metrics", timeout=timeout)
    text = body.decode("utf-8", errors="replace")
    _require(status == 200, f"/metrics returned {status}")
    for name in ("olist_http_requests_total", "olist_predictions_total", "olist_prediction_risk"):
        _require(name in text, f"/metrics does not expose {name}")
    checks.append("metrics: exposed")

    return SmokeResult(
        model_version=str(info["model_version"]),
        order_id=str(prediction["order_id"]),
        late_probability=float(probability),
        risk_level=str(prediction["risk_level"]),
        checks=tuple(checks),
    )
