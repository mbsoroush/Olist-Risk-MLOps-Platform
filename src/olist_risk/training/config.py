"""Training configuration. Stdlib only, so the CLI can import it without the ML extras."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from olist_risk.training.variants import VARIANTS

MODEL_KINDS = tuple(VARIANTS)
DEFAULT_MODELS = ("baseline", "lightgbm")


class TrainingError(RuntimeError):
    """Base class for training problems that deserve a clean message instead of a traceback."""


def default_lgbm_params() -> dict[str, Any]:
    return {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "importance_type": "gain",
        "metric": "average_precision",
        "verbosity": -1,
    }


@dataclass(frozen=True)
class TrainConfig:
    models: tuple[str, ...] = DEFAULT_MODELS
    seed: int = 42
    # Threshold policy: maximise F-beta on the validation split (beta=2 favours recall,
    # because a missed late order costs more than a needless early warning).
    beta: float = 2.0
    top_fractions: tuple[float, ...] = (0.05, 0.10, 0.20)
    # The champion is the model with the best mean lift over the rolling backtest: one validation
    # window is too noisy a judge when the late rate drifts.
    champion_metric: str = "backtest_lift_mean"
    early_stopping_rounds: int = 100
    min_segment_size: int = 300
    register: bool = True
    # Promotion gate: the champion alias only moves if the model also clears these floors on the
    # untouched test split. Otherwise it is registered as a candidate and nothing is promoted.
    min_test_lift: float = 1.2
    min_test_roc_auc: float = 0.55
    # Rolling backtest: train on everything known before each month, evaluate on that month.
    backtest_start: str = "2017-09-01"
    backtest_end: str = "2018-06-01"  # exclusive; also where the test split begins
    backtest_trees: int = 300
    min_backtest_rows: int = 300
    lgbm_params: dict[str, Any] = field(default_factory=default_lgbm_params)

    def __post_init__(self) -> None:
        unknown = [model for model in self.models if model not in MODEL_KINDS]
        if unknown or not self.models:
            raise ValueError(f"models must be a non-empty subset of {MODEL_KINDS}, got {unknown}")
        if self.beta <= 0:
            raise ValueError("beta must be positive")
        if any(not 0 < fraction < 1 for fraction in self.top_fractions):
            raise ValueError("top_fractions must be between 0 and 1")
