"""Small matplotlib figures that are logged as run artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_precision_recall(
    y: np.ndarray, scores: np.ndarray, threshold: float, title: str, path: Path
) -> Path:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    plt = _pyplot()
    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, label=f"PR-AUC {average_precision_score(y, scores):.3f}")
    ax.axhline(float(np.mean(y)), color="grey", linestyle="--", label="late rate (no skill)")
    flagged = scores >= threshold
    if flagged.any() and (y == 1).any():
        ax.scatter(
            [np.sum(flagged & (y == 1)) / np.sum(y == 1)],
            [np.sum(flagged & (y == 1)) / np.sum(flagged)],
            color="red",
            zorder=3,
            label="chosen threshold",
        )
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_calibration(table: pd.DataFrame, title: str, path: Path) -> Path:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5, 5))
    top = float(max(table["mean_predicted"].max(), table["observed_rate"].max(), 0.05))
    ax.plot([0, top], [0, top], color="grey", linestyle="--", label="perfectly calibrated")
    ax.plot(table["mean_predicted"], table["observed_rate"], marker="o", label="model")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed late rate")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_feature_importance(
    importance: list[tuple[str, float]], title: str, path: Path
) -> Path | None:
    if not importance:
        return None
    plt = _pyplot()
    names = [name for name, _ in reversed(importance)]
    values = [value for _, value in reversed(importance)]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5))
    ax.barh(names, values)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_backtest(tables: dict[str, pd.DataFrame], metric: str, title: str, path: Path) -> Path:
    """One line per variant: ``metric`` by evaluation month of the rolling backtest."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, table in tables.items():
        if len(table):
            ax.plot(table["month"], table[metric], marker="o", label=name)
    if metric == "lift":
        ax.axhline(1.0, color="grey", linestyle="--", label="no skill")
    ax.set_xlabel("evaluation month")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
