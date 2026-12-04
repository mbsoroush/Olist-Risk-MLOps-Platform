"""Experiments: compare model variants on validation and on a rolling backtest.

Nothing here touches the test split. A rolling backtest trains on everything whose label was
already known before a month starts, evaluates on that month, and moves forward, so it shows
how performance changes over time instead of resting on a single split.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from olist_risk.constants import EXPERIMENT_NAME, FEATURE_VERSION
from olist_risk.features import assert_no_leakage
from olist_risk.settings import Settings
from olist_risk.training.backtest import backtest_variant
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import fetch_feature_frame, fetch_lineage, split_frames
from olist_risk.training.evaluate import choose_threshold_fbeta, evaluate_split
from olist_risk.training.models import fit_model, predict_scores, prepare_training, resolve_variant
from olist_risk.training.runner import base_params, git_sha, log_backtest, log_evaluation_artifacts
from olist_risk.training.tracking import MlflowTracker, Tracker, ping
from olist_risk.training.variants import Variant


@dataclass
class ExperimentResult:
    variant: str
    run_id: str
    val_metrics: dict[str, float]
    backtest: pd.DataFrame
    backtest_summary: dict[str, float]


def run_experiments(
    frame: pd.DataFrame,
    variants: Sequence[Variant | str],
    cfg: TrainConfig,
    tracker: Tracker,
    lineage: dict[str, Any] | None = None,
    lightgbm_module: Any = None,
) -> list[ExperimentResult]:
    """One MLflow run per variant, with validation metrics and a rolling backtest.

    Variants can be names from ``VARIANTS`` or ``Variant`` objects defined on the spot, so a
    notebook can try an idea and still leave a complete, comparable record.
    """
    lineage = lineage or {}
    frames = split_frames(frame)
    build = str((lineage.get("feature_build") or {}).get("feature_version", FEATURE_VERSION))
    results: list[ExperimentResult] = []

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for item in variants:
            variant = resolve_variant(item)
            assert_no_leakage(variant.features())
            tags = {
                "variant": variant.name,
                "model_kind": variant.algorithm,
                "stage": "experiment",
                "git_sha": git_sha(),
                "feature_version": build,
            }
            with tracker.start_run(f"exp-{variant.name}", tags) as run_id:
                tracker.log_params(base_params(frames, cfg, variant, build))
                tracker.log_params({"description": variant.description})

                train_data, weights = prepare_training(variant, frames.train)
                model, fit_info = fit_model(
                    variant, train_data, frames.valid, cfg, lightgbm_module, weights
                )
                tracker.log_params({**fit_info, "n_fitted_rows": len(train_data)})

                train_scores = predict_scores(model, train_data.X)
                valid_scores = predict_scores(model, frames.valid.X)
                threshold = choose_threshold_fbeta(frames.valid.y, valid_scores, cfg.beta)
                metrics = evaluate_split("train", train_data.y, train_scores, threshold, cfg)
                metrics.update(evaluate_split("val", frames.valid.y, valid_scores, threshold, cfg))
                tracker.log_metrics(metrics)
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

                table = backtest_variant(frame, variant, cfg, lightgbm_module)
                summary = log_backtest(tracker, workdir, variant.name, table)
            results.append(ExperimentResult(variant.name, run_id, metrics, table, summary))
    return results


def format_experiment_report(results: Sequence[ExperimentResult]) -> str:
    """Variants ranked by mean backtest lift, with validation numbers next to it."""

    def score(result: ExperimentResult) -> float:
        return result.backtest_summary.get("backtest_lift_mean", float("-inf"))

    ranked = sorted(results, key=score, reverse=True)
    header = (
        f"{'variant':<22} {'backtest lift':>13} {'worst month':>11} {'folds':>5} "
        f"{'val PR-AUC':>10} {'val ROC':>8}"
    )
    lines = [header]
    for result in ranked:
        summary = result.backtest_summary
        lift = summary.get("backtest_lift_mean")
        worst = summary.get("backtest_lift_min")
        lines.append(
            f"{result.variant:<22} "
            f"{'n/a' if lift is None else f'{lift:.2f}':>13} "
            f"{'n/a' if worst is None else f'{worst:.2f}':>11} "
            f"{int(summary.get('backtest_folds', 0)):>5} "
            f"{result.val_metrics['val_pr_auc']:>10.4f} {result.val_metrics['val_roc_auc']:>8.4f}"
        )
    lines.append("")
    lines.append("lift = PR-AUC divided by the late rate of the month (1.0 means no skill)")
    return "\n".join(lines)


def experiments_from_database(
    settings: Settings,
    names: Sequence[str],
    cfg: TrainConfig,
    tracking_uri: str | None = None,
) -> list[ExperimentResult]:
    from olist_risk.db import connect

    uri = tracking_uri or settings.mlflow_tracking_uri
    ping(uri)
    with connect(settings.database) as conn:
        frame = fetch_feature_frame(conn)
        lineage = fetch_lineage(conn)
    tracker = MlflowTracker(uri, EXPERIMENT_NAME)
    return run_experiments(frame, names, cfg, tracker, lineage)
