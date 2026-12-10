import numpy as np
import pandas as pd
import pytest

from olist_risk.training import evaluate as ev
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import coerce_types
from training_helpers import make_feature_frame


def _random_problem(n=400, seed=1):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    scores = np.clip(0.15 + 0.5 * y * rng.random(n) + 0.2 * rng.random(n), 0, 1)
    return y, scores


def test_confusion_counts_and_operating_point():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.3, 0.1])
    assert ev.confusion_counts(y, scores, 0.5) == (1, 1, 1, 1)
    point = ev.operating_point(y, scores, 0.5, beta=2.0)
    assert point["precision"] == pytest.approx(0.5)
    assert point["recall"] == pytest.approx(0.5)
    assert point["f_beta"] == pytest.approx(0.5)
    assert point["alert_rate"] == pytest.approx(0.5)


def test_operating_point_handles_no_alerts():
    point = ev.operating_point(np.array([1, 0]), np.array([0.2, 0.1]), 0.9, beta=2.0)
    assert (point["precision"], point["recall"], point["f_beta"]) == (0.0, 0.0, 0.0)


def test_chosen_threshold_matches_a_brute_force_search():
    y, scores = _random_problem()
    for beta in (0.5, 1.0, 2.0):
        threshold = ev.choose_threshold_fbeta(y, scores, beta)
        chosen = ev.operating_point(y, scores, threshold, beta)["f_beta"]
        best = max(ev.operating_point(y, scores, t, beta)["f_beta"] for t in np.unique(scores))
        assert chosen == pytest.approx(best)


def test_a_larger_beta_never_lowers_recall():
    y, scores = _random_problem(seed=7)
    recalls = [
        ev.operating_point(y, scores, ev.choose_threshold_fbeta(y, scores, beta), beta)["recall"]
        for beta in (0.5, 1.0, 2.0, 4.0)
    ]
    assert recalls == sorted(recalls)


def test_threshold_needs_positive_examples():
    with pytest.raises(ValueError, match="positive"):
        ev.choose_threshold_fbeta(np.zeros(5, dtype=int), np.linspace(0, 1, 5), 2.0)


def test_constant_scores_flag_everything_or_nothing():
    y = np.array([1, 0, 0, 0])
    threshold = ev.choose_threshold_fbeta(y, np.full(4, 0.3), 2.0)
    assert threshold == pytest.approx(0.3)
    assert ev.operating_point(y, np.full(4, 0.3), threshold, 2.0)["alert_rate"] == 1.0


def test_top_fraction_stats():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.linspace(1.0, 0.1, 10)
    stats = ev.top_fraction_stats(y, scores, 0.2)
    assert stats["precision"] == pytest.approx(1.0)
    assert stats["recall"] == pytest.approx(1.0)
    assert stats["lift"] == pytest.approx(5.0)


def test_calibration_table_covers_every_row_in_ordered_bins():
    y, scores = _random_problem()
    table = ev.calibration_table(y, scores, n_bins=10)
    assert len(table) == 10
    assert table["n"].sum() == len(y)
    assert table["mean_predicted"].is_monotonic_increasing
    assert table["observed_rate"].between(0, 1).all()


def test_rank_metrics_of_a_perfect_and_a_useless_model():
    y = np.array([0, 0, 1, 1, 0, 1])
    perfect = ev.rank_metrics(y, y.astype(float))
    assert perfect["pr_auc"] == pytest.approx(1.0)
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["brier"] == pytest.approx(0.0)
    useless = ev.rank_metrics(y, np.full(len(y), 0.5))
    assert useless["roc_auc"] == pytest.approx(0.5)
    assert useless["pr_auc"] == pytest.approx(0.5)


def test_evaluate_split_names_and_values():
    y, scores = _random_problem()
    cfg = TrainConfig()
    metrics = ev.evaluate_split("val", y, scores, 0.4, cfg)
    for name in (
        "val_pr_auc",
        "val_roc_auc",
        "val_brier",
        "val_prevalence",
        "val_threshold",
        "val_precision",
        "val_recall",
        "val_f_beta",
        "val_alert_rate",
        "val_precision_at_10pct",
        "val_recall_at_5pct",
        "val_lift_at_20pct",
    ):
        assert name in metrics, name
    assert metrics["val_threshold"] == pytest.approx(0.4)
    assert metrics["val_prevalence"] == pytest.approx(y.mean())
    assert all(np.isfinite(value) for value in metrics.values())


def test_segments_and_error_analysis_table():
    X = coerce_types(make_feature_frame(2000)).drop(
        columns=["order_id", "purchase_ts", "split", "label_is_late", "label_delay_days"]
    )
    segments = ev.build_segments(X)
    assert {"seller_history", "seller_state", "category", "distance_band"} <= set(segments)
    cold = int((X["seller_hist_orders"] == 0).sum())
    assert int((segments["seller_history"] == "cold_start").sum()) == cold
    assert "unknown" in set(segments["distance_band"])

    rng = np.random.default_rng(0)
    y = (rng.random(len(X)) < 0.2).astype(int)
    scores = rng.random(len(X))
    table = ev.segment_table(segments, y, scores, 0.5, min_count=100)
    assert list(table.columns) == [
        "dimension",
        "segment",
        "n",
        "late_rate",
        "mean_score",
        "alert_rate",
        "precision",
        "recall",
    ]
    assert (table["n"] >= 100).all()
    history = table[table["dimension"] == "seller_history"]
    assert history["n"].sum() == len(X)
    assert history["late_rate"].between(0, 1).all()


def test_segment_table_drops_small_groups():
    segments = {"group": pd.Series(["a"] * 6 + ["b"] * 2)}
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    scores = np.linspace(0, 1, 8)
    table = ev.segment_table(segments, y, scores, 0.5, min_count=3)
    assert list(table["segment"]) == ["a"]


class _Result:
    def __init__(self, name, value):
        self.name = name
        self.metrics = {"val_pr_auc": value}


def test_champion_has_the_best_metric_and_ties_go_to_the_first():
    results = [_Result("a", 0.4), _Result("b", 0.6), _Result("c", 0.6)]
    assert ev.champion_by_metric(results, "val_pr_auc").name == "b"
    with pytest.raises(ValueError):
        ev.champion_by_metric([], "val_pr_auc")


def test_champion_selection_needs_the_metric_to_exist():
    with pytest.raises(ValueError, match="not computed"):
        ev.champion_by_metric([_Result("a", 0.4)], "backtest_lift_mean")


def _test_metrics(pr_auc, prevalence, roc_auc):
    return {"test_pr_auc": pr_auc, "test_prevalence": prevalence, "test_roc_auc": roc_auc}


def test_the_gate_passes_a_model_with_real_skill():
    assert ev.evaluate_gate(_test_metrics(0.08, 0.036, 0.66), TrainConfig()) == []


def test_the_gate_rejects_a_model_without_skill_and_says_why():
    failures = ev.evaluate_gate(_test_metrics(0.0419, 0.036, 0.471), TrainConfig())
    assert len(failures) == 2
    assert "lift" in failures[0]
    assert "ROC-AUC" in failures[1]


def test_the_gate_floors_are_configurable():
    strict = TrainConfig(min_test_lift=3.0, min_test_roc_auc=0.9)
    assert len(ev.evaluate_gate(_test_metrics(0.08, 0.036, 0.66), strict)) == 2
    lenient = TrainConfig(min_test_lift=0.0, min_test_roc_auc=0.0)
    assert ev.evaluate_gate(_test_metrics(0.04, 0.036, 0.47), lenient) == []


def test_risk_bands_use_the_threshold_and_the_riskiest_tenth():
    scores = np.linspace(0.0, 1.0, 1001)
    bands = ev.compute_risk_bands(scores, threshold=0.3)
    assert bands["medium"] == pytest.approx(0.3)
    assert bands["high"] == pytest.approx(0.9)
    assert (scores >= bands["high"]).mean() == pytest.approx(0.1, abs=0.002)


def test_high_risk_never_starts_below_the_decision_threshold():
    scores = np.linspace(0.0, 0.2, 500)
    bands = ev.compute_risk_bands(scores, threshold=0.5)
    assert bands["high"] == pytest.approx(0.5)
