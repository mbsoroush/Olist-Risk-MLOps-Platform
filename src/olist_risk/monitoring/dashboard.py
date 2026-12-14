"""The Grafana dashboard, built from code.

Queries use the metric names from ``olist_risk.serving.metric_names``, and a test checks both
that every queried series exists and that the committed JSON equals what this module builds.
Stdlib only.
"""

from __future__ import annotations

import json
from typing import Any

from olist_risk.serving import metric_names as m

DATASOURCE = {"type": "prometheus", "uid": "prometheus"}
DASHBOARD_UID = "olist-api"
DASHBOARD_PATH = "monitoring/grafana/dashboards/olist-api.json"
ROUTES = '{path!="/metrics"}'
PREDICT_ROUTES = '{path=~"/predict.*"}'
EXPECTED_HIGH_SHARE = 0.10  # `high` is defined as the riskiest 10% of validation scores


class _Builder:
    def __init__(self) -> None:
        self.panels: list[dict[str, Any]] = []

    def _add(self, panel: dict[str, Any], x: int, y: int, w: int, h: int) -> None:
        panel["id"] = len(self.panels) + 1
        panel["datasource"] = DATASOURCE
        panel["gridPos"] = {"h": h, "w": w, "x": x, "y": y}
        self.panels.append(panel)

    @staticmethod
    def _target(expr: str, legend: str = "", ref: str = "A", instant: bool = False) -> dict:
        target: dict[str, Any] = {
            "refId": ref,
            "expr": expr,
            "legendFormat": legend,
            "datasource": DATASOURCE,
        }
        if instant:
            target.update({"instant": True, "range": False})
        return target

    def stat(
        self, title, expr, pos, unit="short", mappings=None, display_name=None, thresholds=None
    ):
        defaults: dict[str, Any] = {
            "unit": unit,
            "mappings": mappings or [],
            "thresholds": thresholds
            or {"mode": "absolute", "steps": [{"color": "green", "value": None}]},
        }
        if display_name:
            defaults["displayName"] = display_name
        panel = {
            "type": "stat",
            "title": title,
            "targets": [self._target(expr, instant=True)],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                "colorMode": "value",
                "graphMode": "none",
                "textMode": "auto",
            },
        }
        self._add(panel, *pos)

    def timeseries(self, title, queries, pos, unit="short", thresholds=None, description=""):
        defaults: dict[str, Any] = {
            "unit": unit,
            "custom": {"drawStyle": "line", "lineWidth": 2, "fillOpacity": 10},
        }
        if thresholds:
            defaults["thresholds"] = thresholds
            defaults["custom"]["thresholdsStyle"] = {"mode": "line"}
        panel = {
            "type": "timeseries",
            "title": title,
            "description": description,
            "targets": [
                self._target(expr, legend, ref=chr(ord("A") + index))
                for index, (expr, legend) in enumerate(queries)
            ],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {
                "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                "tooltip": {"mode": "multi", "sort": "none"},
            },
        }
        self._add(panel, *pos)

    def piechart(self, title, expr, legend, pos):
        panel = {
            "type": "piechart",
            "title": title,
            "targets": [self._target(expr, legend, instant=True)],
            "fieldConfig": {"defaults": {"unit": "short"}, "overrides": []},
            "options": {
                "pieType": "donut",
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                "legend": {"displayMode": "table", "placement": "right", "values": ["value"]},
            },
        }
        self._add(panel, *pos)


def _high_share(window: str) -> str:
    high = f'sum(increase({m.RISK}{{risk_level="high"}}[{window}]))'
    return f"{high} / sum(increase({m.RISK}[{window}]))"


def build_dashboard() -> dict[str, Any]:
    b = _Builder()
    up_mapping = [
        {
            "type": "value",
            "options": {
                "0": {"text": "DOWN", "color": "red"},
                "1": {"text": "UP", "color": "green"},
            },
        }
    ]
    b.stat("API status", 'min(up{job="olist-api"})', (0, 0, 4, 4), mappings=up_mapping)
    b.stat(
        "Model served",
        f"max by (model_name, model_version, variant) ({m.MODEL_INFO})",
        (4, 0, 5, 4),
        display_name="v${__field.labels.model_version} (${__field.labels.variant})",
    )
    b.stat(
        "Requests (5 min)",
        f"sum(increase({m.HTTP_REQUESTS}{ROUTES}[5m]))",
        (9, 0, 5, 4),
    )
    b.stat(
        "Error rate (5 min)",
        f"sum(rate({m.HTTP_ERRORS}{ROUTES}[5m])) / sum(rate({m.HTTP_REQUESTS}{ROUTES}[5m]))",
        (14, 0, 5, 4),
        unit="percentunit",
        thresholds={
            "mode": "absolute",
            "steps": [
                {"color": "green", "value": None},
                {"color": "orange", "value": 0.02},
                {"color": "red", "value": 0.05},
            ],
        },
    )
    b.stat(
        "Orders scored (5 min)",
        f"sum(increase({m.PREDICTIONS}[5m]))",
        (19, 0, 5, 4),
    )

    b.timeseries(
        "Requests per second by route",
        [(f"sum by (path) (rate({m.HTTP_REQUESTS}{ROUTES}[1m]))", "{{path}}")],
        (0, 4, 8, 8),
        unit="reqps",
    )
    b.timeseries(
        "Errors per second by status",
        [(f"sum by (status) (rate({m.HTTP_ERRORS}{ROUTES}[1m]))", "HTTP {{status}}")],
        (8, 4, 8, 8),
        unit="reqps",
        description="Responses with status 400 and above (validation errors count too).",
    )
    bucket = f"{m.HTTP_LATENCY}_bucket{PREDICT_ROUTES}"
    b.timeseries(
        "Prediction latency (p50, p95, p99)",
        [
            (f"histogram_quantile({q}, sum by (le) (rate({bucket}[5m])))", label)
            for q, label in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99"))
        ],
        (16, 4, 8, 8),
        unit="s",
    )

    b.piechart(
        "Risk level distribution (since start)",
        f"sum by (risk_level) ({m.RISK})",
        "{{risk_level}}",
        (0, 12, 6, 8),
    )
    b.timeseries(
        "Orders per minute by risk level",
        [(f"sum by (risk_level) (rate({m.RISK}[2m])) * 60", "{{risk_level}}")],
        (6, 12, 9, 8),
    )
    b.timeseries(
        "Share of high-risk predictions (drift signal)",
        [(_high_share("15m"), "high-risk share")],
        (15, 12, 9, 8),
        unit="percentunit",
        thresholds={
            "mode": "absolute",
            "steps": [
                {"color": "green", "value": None},
                {"color": "orange", "value": 0.25},
            ],
        },
        description=(
            f"High risk means the riskiest {EXPECTED_HIGH_SHARE:.0%} of validation orders, so "
            "this share should stay near that level. A sustained gap means the inputs drifted."
        ),
    )

    b.timeseries(
        "Predicted probability: mean and p90 (drift signal)",
        [
            (
                f"sum(rate({m.SCORE}_sum[5m])) / sum(rate({m.SCORE}_count[5m]))",
                "mean",
            ),
            (
                f"histogram_quantile(0.9, sum by (le) (rate({m.SCORE}_bucket[5m])))",
                "p90",
            ),
        ],
        (0, 20, 12, 8),
        unit="percentunit",
    )
    b.timeseries(
        "Missing input features (data quality)",
        [
            (
                f"sum(rate({m.MISSING}_sum[5m])) / sum(rate({m.MISSING}_count[5m]))",
                "mean share of missing features",
            )
        ],
        (12, 20, 12, 8),
        unit="percentunit",
    )

    return {
        "uid": DASHBOARD_UID,
        "title": "Olist late-delivery risk API",
        "tags": ["olist", "mlops"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "editable": True,
        "refresh": "10s",
        "time": {"from": "now-30m", "to": "now"},
        "templating": {"list": []},
        "annotations": {"list": []},
        "panels": b.panels,
    }


def dashboard_json() -> str:
    return json.dumps(build_dashboard(), indent=2) + "\n"
