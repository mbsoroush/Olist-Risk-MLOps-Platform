import numpy as np
import pandas as pd
import pytest

from olist_risk.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from olist_risk.serving.explain import explain, linear_drivers, source_feature
from olist_risk.serving.predictor import (
    OrderInput,
    build_frame,
    missing_share,
    predict_orders,
)
from olist_risk.serving.risk import ACTIONS, risk_level
from serving_helpers import make_loaded_model, order_payloads


def _orders(n=5):
    return [OrderInput(p["order_id"], p["features"]) for p in order_payloads(n)]


def test_the_frame_has_exactly_the_model_columns_in_order():
    frame = build_frame([OrderInput("a", {"promised_days": 20, "unknown_field": 1})])
    assert list(frame.columns) == list(FEATURE_COLUMNS)
    assert frame.loc[0, "promised_days"] == 20.0
    assert frame.drop(columns=["promised_days"]).isna().all().all()


def test_numbers_become_floats_and_gaps_become_nan():
    frame = build_frame([OrderInput("a", {"n_items": "3", "distance_km": None, "category": None})])
    for column in NUMERIC_FEATURES:
        assert frame[column].dtype == np.float64
    assert frame.loc[0, "n_items"] == 3.0
    assert pd.isna(frame.loc[0, "distance_km"])
    assert pd.isna(frame.loc[0, "category"])
    assert frame.loc[0, "category"] is not None


def test_missing_share_counts_the_gaps_per_order():
    empty = build_frame([OrderInput("a", {})])
    assert missing_share(empty) == [1.0]
    half = {name: 1.0 for name in NUMERIC_FEATURES[:10]}
    assert missing_share(build_frame([OrderInput("b", half)])) == [pytest.approx(15 / 25)]
    full = {name: 1.0 for name in NUMERIC_FEATURES}
    full.update({name: "x" for name in CATEGORICAL_FEATURES})
    assert missing_share(build_frame([OrderInput("c", full)])) == [0.0]


def test_predictions_match_the_pipeline_and_use_the_risk_bands():
    model = make_loaded_model("baseline")
    orders = _orders(8)
    results = predict_orders(model, orders)
    expected = model.pipeline.predict_proba(build_frame(orders))[:, 1]
    assert [r["order_id"] for r in results] == [o.order_id for o in orders]
    for result, score in zip(results, expected, strict=True):
        assert result["late_probability"] == pytest.approx(score, abs=1e-6)
        assert result["risk_level"] == risk_level(score, model.bands)
        assert result["model_name"] == "olist-late-delivery-risk"
        assert result["model_version"] == "7"
        assert result["explanation"]["suggested_action"] == ACTIONS[result["risk_level"]]


def test_a_linear_model_names_the_main_drivers():
    model = make_loaded_model("baseline")
    orders = _orders(20)
    frame = build_frame(orders)
    results = predict_orders(model, orders)
    assert any(r["explanation"]["drivers"] for r in results)
    for position, result in enumerate(results):
        drivers = result["explanation"]["drivers"]
        assert len(drivers) <= 3
        values = [d["contribution"] for d in drivers]
        assert values == sorted(values, reverse=True)
        assert all(v > 0 for v in values)
        assert all(d["feature"] in FEATURE_COLUMNS for d in drivers)
        if drivers:
            assert drivers[0]["feature"] in result["explanation"]["summary"]
        again = linear_drivers(model.pipeline, frame.iloc[[position]], orders[position].features)
        assert again == drivers


def test_every_transformed_column_maps_back_to_a_feature():
    model = make_loaded_model("baseline")
    names = model.pipeline[:-1].get_feature_names_out()
    assert all(source_feature(str(name)) is not None for name in names)


def test_contributions_add_up_to_the_models_score():
    model = make_loaded_model("baseline")
    orders = _orders(3)
    frame = build_frame(orders)
    prep, estimator = model.pipeline[:-1], model.pipeline[-1]
    encoded = prep.transform(frame)
    dense = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)
    logit = dense @ np.ravel(estimator.coef_) + estimator.intercept_[0]
    np.testing.assert_allclose(logit, estimator.decision_function(prep.transform(frame)))


def test_transformed_column_names_map_to_their_source_feature():
    expected = {
        "num__promised_days": "promised_days",
        "num__missingindicator_distance_km": "distance_km",
        "num__seller_late_rate_90d": "seller_late_rate_90d",
        "cat__category_bed_bath_table": "category",
        "cat__customer_state_SP": "customer_state",
        "cat__seller_state_RJ": "seller_state",
        "cat__main_payment_type_credit_card": "main_payment_type",
    }
    for name, feature in expected.items():
        assert source_feature(name) == feature, name
    assert source_feature("cat__unrelated_thing") is None


def test_a_tree_model_still_gets_a_risk_level_and_an_action_but_no_drivers():
    model = make_loaded_model("lightgbm")
    results = predict_orders(model, _orders(6))
    for result in results:
        assert result["explanation"]["drivers"] == []
        assert result["explanation"]["suggested_action"] == ACTIONS[result["risk_level"]]
        assert 0.0 <= result["late_probability"] <= 1.0


def test_sparse_and_unusual_inputs_are_scored_not_rejected():
    model = make_loaded_model("baseline")
    orders = [
        OrderInput("only-one-field", {"promised_days": 15}),
        OrderInput("nothing", {}),
        OrderInput("new-category", {"category": "never_seen_before", "seller_state": "ZZ"}),
    ]
    results = predict_orders(model, orders)
    assert all(np.isfinite(r["late_probability"]) for r in results)
    assert len(results) == 3


def test_the_summary_sentence_states_probability_and_level():
    text = explain(0.1234, "medium", [{"feature": "distance_km"}])["summary"]
    assert "12.3%" in text
    assert "medium" in text
    assert "distance_km" in text
    assert "drivers" not in explain(0.5, "high", [])["summary"]
