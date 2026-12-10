"""Evaluation: ranking metrics, thresholds, calibration and error analysis.

Everything except ``rank_metrics`` is plain numpy, so it is cheap to test. Labels are 0/1
integers (1 = late) and scores are predicted probabilities of lateness.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from olist_risk.training.config import TrainConfig


def prevalence(y: np.ndarray) -> float:
    return float(np.mean(y))


def confusion_counts(
    y: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn) when everything with score >= threshold is flagged."""
    flagged = scores >= threshold
    positive = y == 1
    tp = int(np.sum(flagged & positive))
    fp = int(np.sum(flagged & ~positive))
    fn = int(np.sum(~flagged & positive))
    tn = int(np.sum(~flagged & ~positive))
    return tp, fp, fn, tn


def operating_point(y: np.ndarray, scores: np.ndarray, threshold: float, beta: float) -> dict:
    tp, fp, fn, tn = confusion_counts(y, scores, threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    denominator = beta**2 * precision + recall
    f_beta = (1 + beta**2) * precision * recall / denominator if denominator else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f_beta": f_beta,
        "alert_rate": (tp + fp) / len(y),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def choose_threshold_fbeta(y: np.ndarray, scores: np.ndarray, beta: float) -> float:
    """The score cut-off that maximises F-beta (flag when score >= threshold)."""
    if int(np.sum(y == 1)) == 0:
        raise ValueError("cannot choose a threshold without positive examples")
    order = np.argsort(-scores, kind="stable")
    ranked_scores = scores[order]
    ranked_y = y[order]
    tp = np.cumsum(ranked_y == 1)
    fp = np.cumsum(ranked_y == 0)
    is_cut = np.append(ranked_scores[1:] != ranked_scores[:-1], True)
    tp, fp, cuts = tp[is_cut], fp[is_cut], ranked_scores[is_cut]
    precision = tp / (tp + fp)
    recall = tp / np.sum(y == 1)
    denominator = beta**2 * precision + recall
    f_beta = np.divide(
        (1 + beta**2) * precision * recall,
        denominator,
        out=np.zeros_like(precision),
        where=denominator > 0,
    )
    return float(cuts[int(np.argmax(f_beta))])


def top_fraction_stats(y: np.ndarray, scores: np.ndarray, fraction: float) -> dict:
    """What happens if only the highest-scored ``fraction`` of orders is flagged."""
    k = max(1, math.ceil(fraction * len(y)))
    top = np.argsort(-scores, kind="stable")[:k]
    tp = int(np.sum(y[top] == 1))
    total_positive = int(np.sum(y == 1))
    precision = tp / k
    base_rate = prevalence(y)
    return {
        "precision": precision,
        "recall": tp / total_positive if total_positive else 0.0,
        "lift": precision / base_rate if base_rate else 0.0,
    }


def calibration_table(y: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of predicted risk with the observed late rate in each."""
    order = np.argsort(scores, kind="stable")
    rows = []
    for number, indices in enumerate(np.array_split(order, n_bins), start=1):
        if len(indices) == 0:
            continue
        rows.append(
            {
                "bin": number,
                "n": len(indices),
                "mean_predicted": float(np.mean(scores[indices])),
                "observed_rate": float(np.mean(y[indices])),
            }
        )
    return pd.DataFrame(rows)


def rank_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    """PR-AUC (average precision), ROC-AUC and Brier score."""
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
    }


def _pct(fraction: float) -> str:
    return f"{round(fraction * 100)}pct"


def evaluate_split(
    prefix: str,
    y: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    cfg: TrainConfig,
) -> dict[str, float]:
    """All scalar metrics of one split, named ``<prefix>_<metric>``.

    The threshold always comes from the validation split; it is only applied here.
    """
    metrics: dict[str, float] = {
        **rank_metrics(y, scores),
        "prevalence": prevalence(y),
        "threshold": threshold,
    }
    point = operating_point(y, scores, threshold, cfg.beta)
    for key in ("precision", "recall", "f_beta", "alert_rate"):
        metrics[key] = point[key]
    for fraction in cfg.top_fractions:
        stats = top_fraction_stats(y, scores, fraction)
        for key, value in stats.items():
            metrics[f"{key}_at_{_pct(fraction)}"] = value
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}


def build_segments(X: pd.DataFrame, top_categories: int = 12) -> dict[str, pd.Series]:
    """Slices of the data that error analysis looks at."""
    category = X["category"].astype(object)
    frequent = category.value_counts().head(top_categories).index
    distance = pd.cut(
        X["distance_km"],
        bins=[-np.inf, 100, 500, 1500, np.inf],
        labels=["<100 km", "100-500 km", "500-1500 km", ">1500 km"],
    ).astype(object)
    return {
        "seller_history": pd.Series(
            np.where(X["seller_hist_orders"] == 0, "cold_start", "has_history"), index=X.index
        ),
        "seller_state": X["seller_state"].astype(object).fillna("unknown"),
        "customer_state": X["customer_state"].astype(object).fillna("unknown"),
        "category": category.where(category.isin(frequent), "other").fillna("unknown"),
        "distance_band": distance.where(distance.notna(), "unknown"),
        "purchase_month": X["purchase_month"].astype("Int64").astype(str),
    }


def segment_table(
    segments: dict[str, pd.Series],
    y: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    min_count: int,
) -> pd.DataFrame:
    """Where does the model do worse? Per segment: size, late rate, mean risk, alerts."""
    flagged = scores >= threshold
    rows = []
    for dimension, values in segments.items():
        frame = pd.DataFrame(
            {"segment": np.asarray(values, dtype=object), "y": y, "score": scores, "flag": flagged}
        )
        for segment, group in frame.groupby("segment", sort=False):
            if len(group) < min_count:
                continue
            tp = int(np.sum(group["flag"] & (group["y"] == 1)))
            positives = int(np.sum(group["y"] == 1))
            flags = int(np.sum(group["flag"]))
            rows.append(
                {
                    "dimension": dimension,
                    "segment": segment,
                    "n": len(group),
                    "late_rate": float(group["y"].mean()),
                    "mean_score": float(group["score"].mean()),
                    "alert_rate": flags / len(group),
                    "precision": tp / flags if flags else float("nan"),
                    "recall": tp / positives if positives else float("nan"),
                }
            )
    columns = [
        "dimension",
        "segment",
        "n",
        "late_rate",
        "mean_score",
        "alert_rate",
        "precision",
        "recall",
    ]
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values(["dimension", "n"], ascending=[True, False]).reset_index(drop=True)


def champion_by_metric(results: Sequence, metric: str):
    """The result with the highest value of ``metric`` (ties: the first one)."""
    if not results:
        raise ValueError("no results to choose from")
    missing = [result for result in results if metric not in result.metrics]
    if missing:
        raise ValueError(f"metric {metric!r} was not computed (no backtest folds in range?)")
    return max(results, key=lambda result: result.metrics[metric])


def evaluate_gate(test_metrics: dict[str, float], cfg: TrainConfig) -> list[str]:
    """Reasons why a model must not be promoted (an empty list means it may be).

    The floors are deliberately modest: they catch a model that has no skill on the test split,
    not one that is merely mediocre.
    """
    failures: list[str] = []
    lift = test_metrics["test_pr_auc"] / test_metrics["test_prevalence"]
    if lift < cfg.min_test_lift:
        failures.append(f"test lift {lift:.2f} is below the minimum {cfg.min_test_lift:.2f}")
    roc = test_metrics["test_roc_auc"]
    if roc < cfg.min_test_roc_auc:
        failures.append(f"test ROC-AUC {roc:.3f} is below the minimum {cfg.min_test_roc_auc:.3f}")
    return failures


def compute_risk_bands(
    scores: np.ndarray, threshold: float, top_fraction: float = 0.10
) -> dict[str, float]:
    """Cut-offs for the API's risk levels: ``medium`` is the chosen decision threshold and
    ``high`` is the score of the riskiest ``top_fraction`` of validation orders."""
    high = float(np.quantile(scores, 1.0 - top_fraction))
    return {"medium": float(threshold), "high": max(float(threshold), high)}
