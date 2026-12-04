import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from olist_risk.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS
from olist_risk.training.config import TrainConfig
from olist_risk.training.data import coerce_types, split_frames
from olist_risk.training.models import (
    feature_importance,
    fit_baseline,
    fit_lightgbm,
    fit_model,
    predict_scores,
    prepare_training,
)
from olist_risk.training.preprocess import baseline_preprocessor, gbm_preprocessor
from olist_risk.training.variants import VARIANTS, Variant
from training_helpers import FakeLightGBM, make_feature_frame


def _frames(n=3000):
    return split_frames(coerce_types(make_feature_frame(n)))


def test_baseline_preprocessor_outputs_numbers_without_gaps():
    frames = _frames()
    transformed = baseline_preprocessor().fit_transform(frames.train.X)
    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    assert dense.shape[0] == len(frames.train)
    assert not np.isnan(dense).any()
    assert dense.shape[1] > len(FEATURE_COLUMNS)  # one-hot columns and missing flags


def test_gbm_preprocessor_keeps_names_and_encodes_categories_as_integers():
    frames = _frames()
    prep = gbm_preprocessor()
    train = prep.fit_transform(frames.train.X)
    assert isinstance(train, pd.DataFrame)
    assert list(train.columns) == list(FEATURE_COLUMNS)
    for column in CATEGORICAL_FEATURES:
        assert train[column].dtype == np.int32
        assert train[column].min() >= -1
    assert train["distance_km"].isna().any()  # numeric gaps are left for the model to handle


def test_gbm_preprocessor_maps_unseen_and_missing_categories_to_minus_one():
    frames = _frames()
    prep = gbm_preprocessor().fit(frames.train.X)
    row = frames.valid.X.head(2).copy()
    row.loc[row.index[0], "category"] = "brand_new_category"
    row.loc[row.index[1], "seller_state"] = np.nan
    out = prep.transform(row)
    assert out.loc[out.index[0], "category"] == -1
    assert out.loc[out.index[1], "seller_state"] == -1


def test_baseline_learns_the_signal_and_returns_probabilities():
    frames = _frames()
    model, info = fit_baseline(frames.train, TrainConfig())
    assert isinstance(model, Pipeline)
    scores = predict_scores(model, frames.valid.X)
    assert scores.shape == (len(frames.valid),)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert roc_auc_score(frames.valid.y, scores) > 0.7
    assert info["lr_random_state"] == 42


def test_baseline_handles_unseen_categories_and_missing_values_at_prediction_time():
    frames = _frames()
    model, _ = fit_baseline(frames.train, TrainConfig())
    row = frames.test.X.head(3).copy()
    row.loc[row.index[0], "category"] = "brand_new_category"
    row.loc[row.index[1], ["distance_km", "seller_late_rate_90d"]] = np.nan
    row.loc[row.index[2], "main_payment_type"] = np.nan
    assert np.isfinite(predict_scores(model, row)).all()


def test_lightgbm_flow_passes_validation_data_and_categorical_columns():
    frames = _frames()
    cfg = TrainConfig(early_stopping_rounds=25)
    model, info = fit_lightgbm(frames.train, frames.valid, cfg, FakeLightGBM)
    classifier = model[-1]
    assert classifier.fit_kwargs["categorical_feature"] == list(CATEGORICAL_FEATURES)
    assert classifier.fit_kwargs["eval_set_shapes"] == [(len(frames.valid), len(FEATURE_COLUMNS))]
    assert classifier.fit_kwargs["callbacks"] == [("early_stopping", 25, False)]
    assert info["lgbm_early_stopping_rounds"] == 25
    assert info["lgbm_best_iteration"] == 60
    assert info["lgbm_random_state"] == 42


def test_the_fitted_pipeline_scores_raw_feature_frames():
    frames = _frames()
    model, _ = fit_lightgbm(frames.train, frames.valid, TrainConfig(), FakeLightGBM)
    scores = predict_scores(model, frames.test.X)
    assert scores.shape == (len(frames.test),)
    assert roc_auc_score(frames.test.y, scores) > 0.7


def test_feature_importance_is_sorted_and_named():
    frames = _frames()
    baseline, _ = fit_baseline(frames.train, TrainConfig())
    trees, _ = fit_lightgbm(frames.train, frames.valid, TrainConfig(), FakeLightGBM)
    for model in (baseline, trees):
        importance = feature_importance(model, top=10)
        assert 0 < len(importance) <= 10
        values = [value for _, value in importance]
        assert values == sorted(values, reverse=True)
        assert all(isinstance(name, str) for name, _ in importance)


def test_unknown_model_kind_is_rejected():
    frames = _frames()
    with pytest.raises(ValueError, match="unknown model kind"):
        fit_model("magic", frames.train, frames.valid, TrainConfig())


def test_prepare_training_keeps_everything_for_plain_variants():
    frames = _frames()
    data, weights = prepare_training(VARIANTS["baseline"], frames.train)
    assert len(data) == len(frames.train)
    assert weights is None


def test_prepare_training_can_use_only_recent_orders():
    frames = _frames()
    cut = pd.Timestamp(frames.train.purchase_ts[len(frames.train) // 2])
    variant = Variant("recent", "logreg", train_since=cut.strftime("%Y-%m-%d"))
    data, _ = prepare_training(variant, frames.train)
    assert 0 < len(data) < len(frames.train)
    assert (data.purchase_ts >= np.datetime64(variant.train_since)).all()
    assert list(data.X.index) == list(range(len(data)))


def test_recency_weights_halve_every_half_life():
    frames = _frames()
    variant = Variant("decay", "logreg", halflife_days=30.0)
    data, weights = prepare_training(variant, frames.train)
    assert weights.max() == pytest.approx(1.0)
    newest = data.purchase_ts.max()
    age_days = (newest - data.purchase_ts) / np.timedelta64(1, "D")
    ratio = weights[np.argmin(np.abs(age_days - 30))] / weights.max()
    assert ratio == pytest.approx(0.5, rel=0.05)
    assert (np.diff(weights[np.argsort(data.purchase_ts)]) >= -1e-12).all()


def test_preprocessors_follow_the_variants_feature_list():
    frames = _frames()
    columns = VARIANTS["baseline_no_calendar"].features()
    transformed = gbm_preprocessor(columns).fit_transform(frames.train.X)
    assert list(transformed.columns) == list(columns)
    benchmark = baseline_preprocessor(("promised_days",)).fit_transform(frames.train.X)
    assert benchmark.shape[0] == len(frames.train)
    assert 1 <= benchmark.shape[1] <= 2  # the value, plus a missing flag if it had gaps


def test_a_variant_model_ignores_the_features_it_dropped():
    frames = _frames()
    model, _ = fit_model("baseline_no_calendar", frames.train, frames.valid, TrainConfig())
    names = model[:-1].get_feature_names_out()
    assert not any("purchase_month" in name or "purchase_hour" in name for name in names)
    assert predict_scores(model, frames.valid.X).shape == (len(frames.valid),)


def test_the_benchmark_variant_learns_from_promised_days_alone():
    frames = _frames()
    model, _ = fit_model("promised_days_only", frames.train, frames.valid, TrainConfig())
    assert roc_auc_score(frames.valid.y, predict_scores(model, frames.valid.X)) > 0.6


def test_lightgbm_without_validation_data_trains_a_fixed_number_of_trees():
    frames = _frames()
    cfg = TrainConfig(backtest_trees=77)
    model, info = fit_lightgbm(frames.train, None, cfg, FakeLightGBM)
    classifier = model[-1]
    assert classifier.fit_kwargs["eval_set_shapes"] == []
    assert classifier.fit_kwargs["callbacks"] is None
    assert info["lgbm_n_estimators"] == 77
    assert info["lgbm_early_stopping_rounds"] is None


def test_variant_overrides_and_weights_reach_lightgbm():
    frames = _frames()
    variant = VARIANTS["lightgbm_decay"]
    data, weights = prepare_training(variant, frames.train)
    model, info = fit_model(variant, data, frames.valid, TrainConfig(), FakeLightGBM, weights)
    classifier = model[-1]
    assert info["lgbm_num_leaves"] == 7
    assert info["lgbm_reg_lambda"] == 20.0
    assert classifier.fit_kwargs["has_weights"] is True
    assert classifier.fit_kwargs["categorical_feature"] == list(variant.categorical_features)
