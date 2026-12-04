import numpy as np
import pytest

from olist_risk.constants import CANDIDATE_ALIAS, CHAMPION_ALIAS, REGISTERED_MODEL_NAME
from olist_risk.features import FEATURE_COLUMNS
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import coerce_types, split_frames
from olist_risk.training.evaluate import choose_threshold_fbeta
from olist_risk.training.models import predict_scores
from olist_risk.training.runner import format_report, run_training
from olist_risk.training.tracking import MemoryTracker
from training_helpers import FakeLightGBM, make_feature_frame


def _frame(n=3000):
    return coerce_types(make_feature_frame(n))


def _cfg(**extra):
    """A config whose backtest window fits the synthetic data (hourly from 2017-01-01)."""
    settings = {
        "backtest_start": "2017-02-01",
        "backtest_end": "2017-04-01",
        "min_backtest_rows": 100,
    }
    return TrainConfig(**{**settings, **extra})


def _run(frame=None, cfg=None):
    tracker = MemoryTracker()
    report = run_training(
        _frame() if frame is None else frame,
        cfg or _cfg(),
        tracker,
        lineage={"feature_build": {"feature_version": "v1"}, "raw_files": []},
        lightgbm_module=FakeLightGBM,
    )
    return report, tracker


def test_every_configured_model_gets_its_own_run_with_metrics_and_a_model():
    report, tracker = _run()
    assert [result.kind for result in report.results] == ["baseline", "lightgbm"]
    assert len(tracker.runs) == 2
    for result in report.results:
        run = tracker.runs[result.run_id]
        assert run["name"] == f"train-{result.kind}"
        assert run["model_uri"] == result.model_uri
        expected = {"val_pr_auc", "val_roc_auc", "val_recall", "train_pr_auc", "backtest_lift_mean"}
        assert expected <= set(run["metrics"])
        assert len(run["steps"]["backtest_lift"]) == int(run["metrics"]["backtest_folds"])
        assert run["params"]["feature_version"] == "v1"
        assert run["params"]["n_features"] == str(len(FEATURE_COLUMNS))
        assert run["tags"]["variant"] == result.kind
        assert run["tags"]["stage"] == "train"
        assert "feature_columns.json" not in run["artifacts"]
        assert any(name.endswith("feature_columns.json") for name in run["artifacts"])


def test_the_champion_has_the_best_backtest_lift_by_default():
    report, _ = _run()
    best = max(report.results, key=lambda result: result.metrics["backtest_lift_mean"])
    assert report.champion is best


def test_the_selection_metric_can_be_changed():
    report, _ = _run(cfg=_cfg(champion_metric="val_pr_auc"))
    best = max(report.results, key=lambda result: result.metrics["val_pr_auc"])
    assert report.champion is best


def test_the_test_split_is_evaluated_only_for_the_champion():
    report, tracker = _run()
    for result in report.results:
        has_test = any(key.startswith("test_") for key in tracker.runs[result.run_id]["metrics"])
        assert has_test == (result is report.champion)
    assert report.test_metrics["test_pr_auc"] > 0


def test_the_threshold_comes_from_validation_only():
    frame = _frame()
    report, _ = _run(frame)

    flipped = frame.copy()
    test_rows = flipped["split"] == "test"
    flipped.loc[test_rows, "label_is_late"] = 1 - flipped.loc[test_rows, "label_is_late"]
    other, _ = _run(flipped)

    for first, second in zip(report.results, other.results, strict=True):
        assert first.threshold == second.threshold
        assert first.metrics["val_pr_auc"] == second.metrics["val_pr_auc"]
    assert report.test_metrics["test_pr_auc"] != other.test_metrics["test_pr_auc"]

    frames = split_frames(frame)
    scores = predict_scores(report.champion.model, frames.valid.X)
    expected = choose_threshold_fbeta(frames.valid.y, scores, _cfg().beta)
    assert report.champion.threshold == pytest.approx(expected)


def test_the_champion_is_registered_once_under_the_champion_alias():
    report, tracker = _run()
    assert len(tracker.registered) == 1
    entry = tracker.registered[0]
    assert entry["name"] == REGISTERED_MODEL_NAME
    assert entry["alias"] == CHAMPION_ALIAS
    assert entry["uri"] == report.champion.model_uri
    assert report.registered_version == entry["version"]


def test_registration_can_be_switched_off():
    report, tracker = _run(cfg=_cfg(register=False))
    assert tracker.registered == []
    assert report.registered_version is None


def test_a_single_model_can_be_trained():
    report, tracker = _run(cfg=_cfg(models=("baseline",)))
    assert [result.kind for result in report.results] == ["baseline"]
    assert report.champion.kind == "baseline"
    assert len(tracker.runs) == 1


def test_error_analysis_and_calibration_artifacts_are_logged_for_validation_and_test():
    report, tracker = _run()
    names = set(tracker.runs[report.champion.run_id]["artifacts"])
    kind = report.champion.kind
    for label in ("val", "test"):
        assert f"error_analysis_{label}_{kind}.csv" in names
        assert f"calibration_{label}_{kind}.png" in names
        assert f"pr_curve_{label}_{kind}.png" in names


def test_model_inputs_never_contain_labels_or_identifiers():
    frames = split_frames(_frame())
    for part in (frames.train, frames.valid, frames.test):
        columns = set(part.X.columns)
        forbidden = {"label_is_late", "label_delay_days", "order_id", "purchase_ts", "split"}
        assert not forbidden & columns


def test_the_report_lists_models_the_champion_and_the_registration():
    report, _ = _run()
    text = format_report(report)
    assert "baseline" in text
    assert "lightgbm" in text
    assert "<- champion" in text
    assert "untouched test split" in text
    assert f"{REGISTERED_MODEL_NAME} version" in text
    assert np.isfinite(report.test_metrics["test_prevalence"])


class _FailingRegistry(MemoryTracker):
    def register_champion(self, model_uri, name, alias):
        raise RuntimeError("registry down")


def test_a_registration_failure_keeps_the_training_results():
    report = run_training(_frame(), _cfg(), _FailingRegistry(), lightgbm_module=FakeLightGBM)
    assert report.registered_version is None
    assert "registry down" in report.registration_error
    assert report.test_metrics["test_pr_auc"] > 0
    assert "registration FAILED" in format_report(report)


def test_a_model_that_clears_the_gate_becomes_the_champion():
    report, tracker = _run()
    assert report.gate_failures == []
    assert report.registered_alias == CHAMPION_ALIAS
    assert tracker.registered[0]["alias"] == CHAMPION_ALIAS
    assert tracker.runs[report.champion.run_id]["metrics"]["test_gate_passed"] == 1.0
    assert "promotion gate passed" in format_report(report)


def test_a_model_that_fails_the_gate_is_registered_only_as_a_candidate():
    report, tracker = _run(cfg=_cfg(min_test_roc_auc=0.999))
    assert report.gate_failures
    assert "ROC-AUC" in report.gate_failures[0]
    assert report.registered_alias == CANDIDATE_ALIAS
    assert len(tracker.registered) == 1
    assert tracker.registered[0]["alias"] == CANDIDATE_ALIAS
    assert tracker.runs[report.champion.run_id]["metrics"]["test_gate_passed"] == 0.0
    text = format_report(report)
    assert "PROMOTION GATE FAILED" in text
    assert f"the {CHAMPION_ALIAS} alias was NOT moved" in text


def test_every_training_run_includes_its_backtest_artifacts():
    report, tracker = _run()
    for result in report.results:
        names = set(tracker.runs[result.run_id]["artifacts"])
        assert f"{result.kind}_backtest.csv" in names
        assert f"{result.kind}_lift.png" in names
