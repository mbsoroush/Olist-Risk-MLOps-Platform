"""Rolling-origin backtest: train on everything whose label was known before each month,
evaluate on that month, move forward. The test split is never used."""

from __future__ import annotations

from typing import Any

import pandas as pd

from olist_risk.features import assert_no_leakage
from olist_risk.training.analysis import label_known_date
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import to_split_data
from olist_risk.training.evaluate import rank_metrics
from olist_risk.training.models import fit_model, predict_scores, prepare_training, resolve_variant
from olist_risk.training.variants import Variant

BACKTEST_COLUMNS = [
    "month",
    "n_train",
    "n_eval",
    "late_rate",
    "pr_auc",
    "roc_auc",
    "brier",
    "lift",
]


def backtest_variant(
    frame: pd.DataFrame,
    variant: Variant | str,
    cfg: TrainConfig,
    lightgbm_module: Any = None,
) -> pd.DataFrame:
    """Rolling-origin backtest of one variant. Returns one row per evaluated month."""
    variant = resolve_variant(variant)
    assert_no_leakage(variant.features())
    data = frame[frame["split"] != "test"].copy()  # the test split is never used here
    data["label_known"] = label_known_date(data)

    rows: list[dict[str, Any]] = []
    starts = pd.date_range(cfg.backtest_start, cfg.backtest_end, freq="MS", inclusive="left")
    for start in starts:
        end = start + pd.offsets.MonthBegin(1)
        evaluate = data[(data["purchase_ts"] >= start) & (data["purchase_ts"] < end)]
        known = data[data["label_known"] <= start]
        if (
            len(evaluate) < cfg.min_backtest_rows
            or evaluate["label_is_late"].nunique() < 2
            or known["label_is_late"].nunique() < 2
        ):
            continue
        prepared, weights = prepare_training(variant, to_split_data(known, "train"))
        if len(prepared) == 0 or prepared.y.min() == prepared.y.max():
            continue  # nothing (or only one class) to learn from yet, for example train_since
        fold = to_split_data(evaluate, "fold")
        model, _ = fit_model(variant, prepared, None, cfg, lightgbm_module, weights)
        metrics = rank_metrics(fold.y, predict_scores(model, fold.X))
        late_rate = float(fold.y.mean())
        rows.append(
            {
                "month": start.strftime("%Y-%m"),
                "n_train": len(prepared),
                "n_eval": len(fold),
                "late_rate": late_rate,
                **metrics,
                "lift": metrics["pr_auc"] / late_rate,
            }
        )
    return pd.DataFrame(rows, columns=BACKTEST_COLUMNS)


def summarize_backtest(table: pd.DataFrame) -> dict[str, float]:
    if table.empty:
        return {"backtest_folds": 0.0}
    return {
        "backtest_folds": float(len(table)),
        "backtest_pr_auc_mean": float(table["pr_auc"].mean()),
        "backtest_roc_auc_mean": float(table["roc_auc"].mean()),
        "backtest_lift_mean": float(table["lift"].mean()),
        "backtest_lift_min": float(table["lift"].min()),
    }
