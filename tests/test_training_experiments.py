import numpy as np
import pandas as pd

from olist_risk.training.analysis import label_known_date
from olist_risk.training.backtest import BACKTEST_COLUMNS, backtest_variant, summarize_backtest
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import coerce_types
from olist_risk.training.experiments import format_experiment_report, run_experiments
from olist_risk.training.tracking import MemoryTracker
from olist_risk.training.variants import VARIANTS, Variant
from training_helpers import FakeLightGBM, make_feature_frame


def _frame():
    return coerce_types(make_feature_frame(6000, start="2017-03-01", freq="3h"))


def _cfg(**extra):
    settings = {
        "backtest_start": "2017-06-01",
        "backtest_end": "2018-01-01",
        "min_backtest_rows": 150,
    }
    return TrainConfig(**{**settings, **extra})


def test_backtest_returns_one_row_per_evaluated_month():
    table = backtest_variant(_frame(), "baseline", _cfg(), FakeLightGBM)
    assert list(table.columns) == BACKTEST_COLUMNS
    assert 5 <= len(table) <= 7
    assert table["month"].is_monotonic_increasing
    assert (table["lift"] == table["pr_auc"] / table["late_rate"]).all()


def test_backtest_uses_an_expanding_window_of_known_labels_only():
    frame = _frame()
    table = backtest_variant(frame, "baseline", _cfg(), FakeLightGBM)
    assert table["n_train"].is_monotonic_increasing

    usable = frame[frame["split"] != "test"]
    known = label_known_date(usable)
    first = pd.Timestamp(table.loc[0, "month"] + "-01")
    assert table.loc[0, "n_train"] == int((known <= first).sum())
    assert table.loc[0, "n_train"] < int((usable["purchase_ts"] < first).sum())


def test_backtest_never_looks_at_the_test_split():
    frame = _frame()
    flipped = frame.copy()
    rows = flipped["split"] == "test"
    flipped.loc[rows, "label_is_late"] = 1 - flipped.loc[rows, "label_is_late"]
    first = backtest_variant(frame, "baseline", _cfg(), FakeLightGBM)
    second = backtest_variant(flipped, "baseline", _cfg(), FakeLightGBM)
    pd.testing.assert_frame_equal(first, second)


def test_variants_with_a_training_window_skip_months_that_have_no_training_data():
    frame = _frame()
    late = Variant("late_start", "logreg", train_since="2017-10-01")
    table = backtest_variant(frame, late, _cfg(), FakeLightGBM)
    assert table["month"].iloc[0] >= "2017-10"


def test_summary_of_an_empty_backtest_is_safe():
    assert summarize_backtest(pd.DataFrame(columns=BACKTEST_COLUMNS)) == {"backtest_folds": 0.0}


def test_experiments_log_one_run_per_variant_without_models_or_test_results():
    tracker = MemoryTracker()
    names = ["baseline", "baseline_no_calendar", "lightgbm_regularized"]
    results = run_experiments(_frame(), names, _cfg(), tracker, lightgbm_module=FakeLightGBM)
    assert [r.variant for r in results] == names
    assert len(tracker.runs) == 3
    assert tracker.registered == []
    for result in results:
        run = tracker.runs[result.run_id]
        assert run["tags"]["stage"] == "experiment"
        assert run["tags"]["variant"] == result.variant
        assert run["model_uri"] is None
        assert not any(key.startswith("test_") for key in run["metrics"])
        assert {"val_pr_auc", "backtest_lift_mean", "backtest_folds"} <= set(run["metrics"])
        assert len(run["steps"]["backtest_lift"]) == len(result.backtest)
        assert any(name.endswith("_backtest.csv") for name in run["artifacts"])
        assert any(name.endswith("_lift.png") for name in run["artifacts"])


def test_experiments_accept_variants_defined_on_the_spot():
    tracker = MemoryTracker()
    idea = Variant("my_idea", "logreg", "no distance", drop=("distance_km",))
    results = run_experiments(_frame(), [idea], _cfg(), tracker, lightgbm_module=FakeLightGBM)
    assert results[0].variant == "my_idea"
    assert tracker.runs[results[0].run_id]["params"]["dropped_features"] == '["distance_km"]'


def test_experiments_do_not_depend_on_the_test_labels():
    frame = _frame()
    flipped = frame.copy()
    rows = flipped["split"] == "test"
    flipped.loc[rows, "label_is_late"] = 1 - flipped.loc[rows, "label_is_late"]
    first = run_experiments(frame, ["baseline"], _cfg(), MemoryTracker())[0]
    second = run_experiments(flipped, ["baseline"], _cfg(), MemoryTracker())[0]
    assert first.val_metrics == second.val_metrics
    assert first.backtest_summary == second.backtest_summary


def test_the_report_ranks_variants_by_backtest_lift():
    results = run_experiments(_frame(), ["baseline", "promised_days_only"], _cfg(), MemoryTracker())
    text = format_experiment_report(results)
    lifts = {r.variant: r.backtest_summary["backtest_lift_mean"] for r in results}
    best = max(lifts, key=lifts.get)
    assert text.splitlines()[1].startswith(best)
    assert "lift = PR-AUC divided by the late rate" in text
    assert np.isfinite(lifts[best])


def test_every_registered_variant_can_be_backtested():
    frame = _frame()
    for name in VARIANTS:
        table = backtest_variant(frame, name, _cfg(), FakeLightGBM)
        assert len(table) >= 3, name
