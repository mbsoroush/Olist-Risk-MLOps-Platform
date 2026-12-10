"""Experiment tracking behind a small interface.

``MlflowTracker`` talks to MLflow; ``MemoryTracker`` records the same calls in memory, so
the training flow can be tested without a server. ``mlflow`` is imported lazily.
"""

from __future__ import annotations

import json
import math
import tempfile
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from olist_risk.training.config import TrainingError


class TrackingError(TrainingError):
    """The experiment tracking server is not usable."""


def ping(tracking_uri: str, timeout: float = 3.0) -> None:
    """Fail fast (instead of retrying for minutes) when an MLflow server is not reachable."""
    if not tracking_uri.startswith(("http://", "https://")):
        return
    url = f"{tracking_uri.rstrip('/')}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout):  # noqa: S310
            return
    except Exception as exc:
        raise TrackingError(
            f"MLflow is not reachable at {tracking_uri} ({exc}). "
            "Start it with `make mlflow-start` (no Docker) or `make mlflow-up` (Docker)."
        ) from exc


def feature_signature() -> Any:
    """The model's input/output contract, built from ``features.py`` instead of guessed from a
    few example rows: every feature is optional (the pipeline imputes gaps) and the output is
    the probability of a late delivery, one float per order."""
    import numpy as np
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema, TensorSpec

    from olist_risk.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

    inputs = [ColSpec("double", name, required=False) for name in NUMERIC_FEATURES]
    inputs += [ColSpec("string", name, required=False) for name in CATEGORICAL_FEATURES]
    outputs = Schema([TensorSpec(np.dtype("float64"), (-1,))])
    return ModelSignature(inputs=Schema(inputs), outputs=outputs)


def untrusted_types(model: Any) -> list[str]:
    """Types inside our own fitted pipeline that the pickle-free ``skops`` format does not trust
    by default (for example ``numpy.dtype``). MLflow stores this explicit allow-list with the
    model, and loading refuses any type that is not on it."""
    import skops.io

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.skops"
        skops.io.dump(model, path)
        return sorted(skops.io.get_untrusted_types(file=path))


class Tracker(Protocol):
    def start_run(self, run_name: str, tags: dict[str, str]) -> Any: ...

    def resume_run(self, run_id: str) -> Any: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...

    def log_artifact(self, path: Path) -> None: ...

    def log_model(self, model: Any, x_example: pd.DataFrame, y_example: Any) -> str: ...

    def register_champion(self, model_uri: str, name: str, alias: str) -> str: ...


def _finite(metrics: dict[str, float]) -> dict[str, float]:
    return {key: float(value) for key, value in metrics.items() if math.isfinite(float(value))}


def _stringify(value: Any) -> str:
    if isinstance(value, dict | list | tuple):
        return json.dumps(value, default=str)
    return str(value)


class MemoryTracker:
    """Records everything in memory (for tests)."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.registered: list[dict[str, str]] = []
        self._stack: list[str] = []

    @contextmanager
    def start_run(self, run_name: str, tags: dict[str, str]) -> Iterator[str]:
        run_id = f"run-{len(self.runs) + 1}"
        self.runs[run_id] = {
            "name": run_name,
            "tags": dict(tags),
            "params": {},
            "metrics": {},
            "steps": {},
            "artifacts": [],
            "model_uri": None,
        }
        self._stack.append(run_id)
        try:
            yield run_id
        finally:
            self._stack.pop()

    @contextmanager
    def resume_run(self, run_id: str) -> Iterator[str]:
        self._stack.append(run_id)
        try:
            yield run_id
        finally:
            self._stack.pop()

    @property
    def _run(self) -> dict[str, Any]:
        return self.runs[self._stack[-1]]

    def log_params(self, params: dict[str, Any]) -> None:
        self._run["params"].update({key: _stringify(value) for key, value in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if step is None:
            self._run["metrics"].update(_finite(metrics))
        else:
            for key, value in _finite(metrics).items():
                self._run["steps"].setdefault(key, []).append((step, value))

    def log_artifact(self, path: Path) -> None:
        self._run["artifacts"].append(Path(path).name)

    def log_model(self, model: Any, x_example: pd.DataFrame, y_example: Any) -> str:
        uri = f"memory://{self._stack[-1]}/model"
        self._run["model_uri"] = uri
        return uri

    def register_champion(self, model_uri: str, name: str, alias: str) -> str:
        version = str(len(self.registered) + 1)
        self.registered.append({"uri": model_uri, "name": name, "alias": alias, "version": version})
        return version


class MlflowTracker:
    """Tracker backed by MLflow (a tracking server or a local SQLite store)."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        artifact_location: str | None = None,
    ) -> None:
        import mlflow

        self._mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        if artifact_location and mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
        mlflow.set_experiment(experiment_name)

    @contextmanager
    def start_run(self, run_name: str, tags: dict[str, str]) -> Iterator[str]:
        with self._mlflow.start_run(run_name=run_name, tags=tags) as run:
            yield run.info.run_id

    @contextmanager
    def resume_run(self, run_id: str) -> Iterator[str]:
        with self._mlflow.start_run(run_id=run_id) as run:
            yield run.info.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        self._mlflow.log_params({key: _stringify(value) for key, value in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._mlflow.log_metrics(_finite(metrics), step=step)

    def log_artifact(self, path: Path) -> None:
        self._mlflow.log_artifact(str(path))

    def log_model(self, model: Any, x_example: pd.DataFrame, y_example: Any) -> str:
        import mlflow.sklearn
        from mlflow.models import infer_signature

        try:
            signature = feature_signature()
        except Exception:
            try:
                signature = infer_signature(x_example, y_example)
            except Exception:
                signature = None
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=x_example.head(5),
            skops_trusted_types=untrusted_types(model),
        )
        return info.model_uri

    def register_champion(self, model_uri: str, name: str, alias: str) -> str:
        from mlflow import MlflowClient

        version = self._mlflow.register_model(model_uri, name)
        MlflowClient().set_registered_model_alias(name, alias, version.version)
        return str(version.version)
