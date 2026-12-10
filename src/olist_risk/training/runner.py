"""The training flow: fit every model, pick the champion on validation, test it once, register it.

``run_training`` depends only on a DataFrame and a ``Tracker``, so the whole flow runs in
tests without a database or an MLflow server. The Airflow DAG in a later part calls the same
function.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from olist_risk.constants import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    EXPERIMENT_NAME,
    FEATURE_VERSION,
    REGISTERED_MODEL_NAME,
)
from olist_risk.features import SPLIT_BOUNDARIES, assert_no_leakage
from olist_risk.settings import Settings
from olist_risk.training.backtest import backtest_variant, summarize_backtest
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import Frames, fetch_feature_frame, fetch_lineage, split_frames
from olist_risk.training.evaluate import (
    build_segments,
    calibration_table,
    champion_by_metric,
    choose_threshold_fbeta,
    compute_risk_bands,
    evaluate_gate,
    evaluate_split,
    segment_table,
)
from olist_risk.training.models import (
    feature_importance,
    fit_model,
    predict_scores,
    prepare_training,
    resolve_variant,
)
from olist_risk.training.plots import (
    plot_backtest,
    plot_calibration,
    plot_feature_importance,
    plot_precision_recall,
)
from olist_risk.training.tracking import MlflowTracker, Tracker, ping
from olist_risk.training.variants import Variant


@dataclass
class ModelResult:
    kind: str
    run_id: str
    model: Pipeline
    threshold: float
    metrics: dict[str, float]
    model_uri: str


@dataclass
class TrainingReport:
    results: list[ModelResult]
    champion: ModelResult
    test_metrics: dict[str, float]
    registered_version: str | None
    registration_error: str | None = None
    gate_failures: list[str] | None = None
    registered_alias: str | None = None


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def log_evaluation_artifacts(
    tracker: Tracker,
    workdir: Path,
    label: str,
    frames_x: pd.DataFrame,
    y: Any,
    scores: Any,
    threshold: float,
    cfg: TrainConfig,
) -> None:
    """Plots and tables for one split: precision-recall, calibration, error analysis."""
    title = f"{label} split"
    calibration = calibration_table(y, scores)
    calibration_csv = workdir / f"calibration_{label}.csv"
    calibration.to_csv(calibration_csv, index=False)
    errors = segment_table(build_segments(frames_x), y, scores, threshold, cfg.min_segment_size)
    errors_csv = workdir / f"error_analysis_{label}.csv"
    errors.to_csv(errors_csv, index=False)
    paths = [
        plot_precision_recall(
            y, scores, threshold, f"Precision-recall ({title})", workdir / f"pr_curve_{label}.png"
        ),
        plot_calibration(
            calibration, f"Calibration ({title})", workdir / f"calibration_{label}.png"
        ),
        calibration_csv,
        errors_csv,
    ]
    for path in paths:
        tracker.log_artifact(path)


def log_backtest(tracker: Tracker, workdir: Path, name: str, table: pd.DataFrame) -> dict:
    """Log a backtest: per-month metrics as steps, a summary, the table and a lift plot."""
    for step, row in enumerate(table.itertuples(index=False)):
        tracker.log_metrics(
            {
                "backtest_pr_auc": row.pr_auc,
                "backtest_roc_auc": row.roc_auc,
                "backtest_lift": row.lift,
                "backtest_late_rate": row.late_rate,
            },
            step=step,
        )
    summary = summarize_backtest(table)
    tracker.log_metrics(summary)
    csv_path = workdir / f"{name}_backtest.csv"
    table.to_csv(csv_path, index=False)
    tracker.log_artifact(csv_path)
    if len(table):
        figure = plot_backtest(
            {name: table}, "lift", f"Backtest lift by month ({name})", workdir / f"{name}_lift.png"
        )
        tracker.log_artifact(figure)
    return summary


def base_params(frames: Frames, cfg: TrainConfig, variant: Variant, feature_version: str) -> dict:
    """Parameters every run records: what the model was, what data it saw, how it is judged."""
    return {
        "variant": variant.name,
        "algorithm": variant.algorithm,
        "seed": cfg.seed,
        "threshold_policy": f"max_f{cfg.beta:g}_on_validation",
        "champion_metric": cfg.champion_metric,
        "feature_version": feature_version,
        "n_features": len(variant.features()),
        "dropped_features": list(variant.drop),
        "train_since": variant.train_since,
        "halflife_days": variant.halflife_days,
        "n_train": len(frames.train),
        "n_valid": len(frames.valid),
        "n_test": len(frames.test),
        "late_rate_train": round(float(frames.train.y.mean()), 5),
        "late_rate_valid": round(float(frames.valid.y.mean()), 5),
        "late_rate_test": round(float(frames.test.y.mean()), 5),
        "split_boundaries": list(SPLIT_BOUNDARIES),
    }


def _train_one(
    name: str,
    frame: pd.DataFrame,
    frames: Frames,
    cfg: TrainConfig,
    tracker: Tracker,
    workdir: Path,
    lineage: dict[str, Any],
    lightgbm_module: Any,
) -> ModelResult:
    variant = resolve_variant(name)
    assert_no_leakage(variant.features())
    build = (lineage.get("feature_build") or {}).get("feature_version", FEATURE_VERSION)
    tags = {
        "variant": variant.name,
        "model_kind": variant.algorithm,
        "stage": "train",
        "git_sha": git_sha(),
        "feature_version": str(build),
    }
    with tracker.start_run(f"train-{variant.name}", tags) as run_id:
        tracker.log_params(base_params(frames, cfg, variant, str(build)))

        train_data, weights = prepare_training(variant, frames.train)
        started = time.perf_counter()
        model, fit_info = fit_model(
            variant, train_data, frames.valid, cfg, lightgbm_module, weights
        )
        fit_seconds = time.perf_counter() - started
        tracker.log_params({**fit_info, "n_fitted_rows": len(train_data)})

        train_scores = predict_scores(model, train_data.X)
        valid_scores = predict_scores(model, frames.valid.X)
        threshold = choose_threshold_fbeta(frames.valid.y, valid_scores, cfg.beta)

        metrics = {"fit_seconds": fit_seconds}
        metrics.update(evaluate_split("train", train_data.y, train_scores, threshold, cfg))
        metrics.update(evaluate_split("val", frames.valid.y, valid_scores, threshold, cfg))
        tracker.log_metrics(metrics)

        table = backtest_variant(frame, variant, cfg, lightgbm_module)
        metrics.update(log_backtest(tracker, workdir, variant.name, table))

        log_evaluation_artifacts(
            tracker,
            workdir,
            f"val_{variant.name}",
            frames.valid.X,
            frames.valid.y,
            valid_scores,
            threshold,
            cfg,
        )
        importance = feature_importance(model)
        figure = plot_feature_importance(
            importance, f"Top features ({variant.name})", workdir / f"importance_{variant.name}.png"
        )
        if figure is not None:
            tracker.log_artifact(figure)
        for file_name, payload in (
            ("feature_columns.json", list(variant.features())),
            ("data_lineage.json", lineage),
            (
                "threshold.json",
                {
                    "threshold": threshold,
                    "policy": f"max F{cfg.beta:g}",
                    "risk_bands": compute_risk_bands(valid_scores, threshold),
                },
            ),
        ):
            path = workdir / f"{variant.name}_{file_name}"
            path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            tracker.log_artifact(path)

        model_uri = tracker.log_model(model, frames.valid.X.head(100), valid_scores[:100])
    return ModelResult(variant.name, run_id, model, threshold, metrics, model_uri)


def run_training(
    frame: pd.DataFrame,
    cfg: TrainConfig,
    tracker: Tracker,
    lineage: dict[str, Any] | None = None,
    lightgbm_module: Any = None,
) -> TrainingReport:
    """Train all configured models, choose the champion on the backtest, test it once, and
    promote it only if it also clears the test gate."""
    lineage = lineage or {}
    frames = split_frames(frame)

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        results = [
            _train_one(kind, frame, frames, cfg, tracker, workdir, lineage, lightgbm_module)
            for kind in cfg.models
        ]
        champion = champion_by_metric(results, cfg.champion_metric)

        # The test split is touched exactly once: for the champion, with the validation threshold.
        test_scores = predict_scores(champion.model, frames.test.X)
        test_metrics = evaluate_split("test", frames.test.y, test_scores, champion.threshold, cfg)
        gate_failures = evaluate_gate(test_metrics, cfg)
        with tracker.resume_run(champion.run_id):
            tracker.log_metrics({**test_metrics, "test_gate_passed": 0.0 if gate_failures else 1.0})
            log_evaluation_artifacts(
                tracker,
                workdir,
                f"test_{champion.kind}",
                frames.test.X,
                frames.test.y,
                test_scores,
                champion.threshold,
                cfg,
            )

    version = None
    registration_error = None
    alias = CANDIDATE_ALIAS if gate_failures else CHAMPION_ALIAS
    if cfg.register:
        try:
            version = tracker.register_champion(champion.model_uri, REGISTERED_MODEL_NAME, alias)
        except Exception as exc:  # the runs are already logged; do not lose the results
            registration_error = f"{type(exc).__name__}: {exc}"
    return TrainingReport(
        results,
        champion,
        test_metrics,
        version,
        registration_error,
        gate_failures,
        alias if version else None,
    )


def train_from_database(
    settings: Settings, cfg: TrainConfig, tracking_uri: str | None = None
) -> TrainingReport:
    from olist_risk.db import connect

    uri = tracking_uri or settings.mlflow_tracking_uri
    ping(uri)
    with connect(settings.database) as conn:
        frame = fetch_feature_frame(conn)
        lineage = fetch_lineage(conn)
    tracker = MlflowTracker(uri, EXPERIMENT_NAME)
    return run_training(frame, cfg, tracker, lineage)


def format_report(report: TrainingReport) -> str:
    """A compact comparison table plus the champion's test result and the promotion decision."""
    lines = [
        f"{'model':<22} {'backtest lift':>13} {'val PR-AUC':>10} {'val ROC':>8} {'recall':>7} "
        f"{'precision':>9} {'alert rate':>10}"
    ]
    for result in report.results:
        m = result.metrics
        mark = "  <- champion candidate" if result is report.champion else ""
        lift = m.get("backtest_lift_mean")
        lift_text = "n/a" if lift is None else f"{lift:.2f}"
        lines.append(
            f"{result.kind:<22} {lift_text:>13} {m['val_pr_auc']:>10.4f} {m['val_roc_auc']:>8.4f} "
            f"{m['val_recall']:>7.3f} {m['val_precision']:>9.3f} {m['val_alert_rate']:>10.3f}"
            f"{mark}"
        )
    t = report.test_metrics
    lines.append("")
    lines.append(
        f"candidate on the untouched test split: PR-AUC {t['test_pr_auc']:.4f} "
        f"(late rate {t['test_prevalence']:.1%}), ROC-AUC {t['test_roc_auc']:.4f}, "
        f"recall {t['test_recall']:.3f}, precision {t['test_precision']:.3f}, "
        f"alert rate {t['test_alert_rate']:.3f}"
    )
    if report.gate_failures:
        lines.append("PROMOTION GATE FAILED: " + "; ".join(report.gate_failures))
        lines.append(f"the {CHAMPION_ALIAS} alias was NOT moved")
    else:
        lines.append("promotion gate passed")
    if report.registered_version:
        lines.append(
            f"registered as {REGISTERED_MODEL_NAME} version {report.registered_version} "
            f"(alias {report.registered_alias})"
        )
    elif report.registration_error:
        reason = report.registration_error[:300]
        lines.append(f"registration FAILED (the runs are logged): {reason}")
    return "\n".join(lines)
