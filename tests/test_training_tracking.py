import numpy as np
import pytest

from olist_risk.constants import CHAMPION_ALIAS, REGISTERED_MODEL_NAME
from olist_risk.training.config import TrainConfig, TrainingError
from olist_risk.training.data import coerce_types, split_frames
from olist_risk.training.models import fit_baseline, predict_scores
from olist_risk.training.runner import run_training
from olist_risk.training.tracking import (
    MemoryTracker,
    MlflowTracker,
    TrackingError,
    ping,
    untrusted_types,
)
from training_helpers import make_feature_frame


def test_ping_ignores_local_stores():
    assert ping("sqlite:///some.db") is None


def test_ping_fails_fast_with_a_helpful_message_when_the_server_is_down():
    with pytest.raises(TrackingError, match="make mlflow-up"):
        ping("http://127.0.0.1:1", timeout=0.5)


def test_tracking_errors_are_training_errors():
    assert issubclass(TrackingError, TrainingError)


def test_memory_tracker_records_runs_and_drops_non_finite_metrics():
    tracker = MemoryTracker()
    with tracker.start_run("demo", {"k": "v"}) as run_id:
        tracker.log_params({"a": 1, "b": {"x": 2}})
        tracker.log_metrics({"good": 0.5, "bad": float("nan"), "inf": float("inf")})
    run = tracker.runs[run_id]
    assert run["params"] == {"a": "1", "b": '{"x": 2}'}
    assert run["metrics"] == {"good": 0.5}
    with tracker.resume_run(run_id):
        tracker.log_metrics({"later": 1.0})
    assert tracker.runs[run_id]["metrics"]["later"] == 1.0


def test_untrusted_types_lists_what_our_pipelines_need_skops_to_trust():
    pytest.importorskip("skops")
    frames = split_frames(coerce_types(make_feature_frame(1500)))
    model, _ = fit_baseline(frames.train, TrainConfig())
    types = untrusted_types(model)
    assert "numpy.dtype" in types
    assert all(isinstance(name, str) for name in types)


def test_mlflow_round_trip_registers_a_champion_that_loads_by_alias(tmp_path):
    """The key MLOps guarantee: the registered artifact scores exactly like the trained model."""
    pytest.importorskip("mlflow")
    pytest.importorskip("lightgbm")
    import mlflow.sklearn

    tracker = MlflowTracker(
        f"sqlite:///{tmp_path / 'mlflow.db'}",
        "olist-test",
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    cfg = TrainConfig(
        lgbm_params={
            "n_estimators": 60,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_child_samples": 20,
            "importance_type": "gain",
            "metric": "average_precision",
            "verbosity": -1,
        },
        early_stopping_rounds=10,
        backtest_start="2017-02-01",
        backtest_end="2017-04-01",
        min_backtest_rows=100,
        backtest_trees=40,
        min_test_lift=0.0,
        min_test_roc_auc=0.0,
    )
    frame = coerce_types(make_feature_frame(3000))
    report = run_training(frame, cfg, tracker)

    assert report.registered_version is not None
    uri = f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
    loaded = mlflow.sklearn.load_model(uri)
    X_test = split_frames(frame).test.X
    expected = predict_scores(report.champion.model, X_test)
    actual = np.asarray(loaded.predict_proba(X_test)[:, 1], dtype=float)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)

    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    assert str(version.version) == report.registered_version
    run = client.get_run(report.champion.run_id)
    assert "test_pr_auc" in run.data.metrics
    assert "val_pr_auc" in run.data.metrics


def test_the_model_signature_follows_the_feature_contract():
    pytest.importorskip("mlflow")
    from olist_risk.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
    from olist_risk.training.tracking import feature_signature

    signature = feature_signature()
    columns = signature.inputs.inputs
    assert [column.name for column in columns] == list(FEATURE_COLUMNS)
    assert not any(column.required for column in columns)
    types = {column.name: str(column.type) for column in columns}
    assert all("double" in types[name] for name in NUMERIC_FEATURES)
    assert all("string" in types[name] for name in CATEGORICAL_FEATURES)
    assert signature.outputs.inputs[0].shape == (-1,)
