"""Loading the champion model (and what is needed to use it) from the MLflow registry.

``mlflow`` is imported lazily, so this module can be imported without it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from olist_risk.constants import REGISTERED_MODEL_NAME
from olist_risk.features import FEATURE_COLUMNS
from olist_risk.serving.risk import RiskBands, parse_risk_bands


@dataclass(frozen=True)
class LoadedModel:
    """Everything the service needs to know about the model it serves."""

    pipeline: Any
    name: str
    version: str
    alias: str
    run_id: str
    variant: str
    bands: RiskBands
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    loaded_at: str = ""
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS


def read_bands(run_id: str, variant: str, run_metrics: dict[str, float]) -> RiskBands:
    """Risk bands from the training artifact; the logged validation threshold for older runs."""
    import mlflow.artifacts

    try:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=f"{variant}_threshold.json"
        )
        with open(path, encoding="utf-8") as handle:
            return parse_risk_bands(json.load(handle))
    except Exception:
        if "val_threshold" not in run_metrics:
            raise
        return parse_risk_bands({"threshold": run_metrics["val_threshold"]})


def load_champion(
    tracking_uri: str,
    alias: str,
    name: str = REGISTERED_MODEL_NAME,
) -> LoadedModel:
    """Load the model version that carries ``alias`` in the registry."""
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    version = client.get_model_version_by_alias(name, alias)
    run = client.get_run(version.run_id)
    variant = run.data.tags.get("variant", "unknown")
    pipeline = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    return LoadedModel(
        pipeline=pipeline,
        name=name,
        version=str(version.version),
        alias=alias,
        run_id=version.run_id,
        variant=variant,
        bands=read_bands(version.run_id, variant, dict(run.data.metrics)),
        metrics={key: float(value) for key, value in run.data.metrics.items()},
        tags=dict(run.data.tags),
        loaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
