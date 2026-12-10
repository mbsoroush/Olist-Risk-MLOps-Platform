"""HTTP-level tests of the API with a fitted model and no MLflow server."""

import pytest

from serving_helpers import make_loaded_model, order_payloads


def _client(loader=None):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from olist_risk.serving.app import create_app

    model = make_loaded_model("baseline", version="7")
    return TestClient(create_app(loader or (lambda: model))), model


def _broken_loader():
    raise RuntimeError("registry unreachable")


def _value(text, prefix):
    for line in text.splitlines():
        if line.startswith(prefix):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{prefix!r} not found in the metrics")


def test_health_reports_a_loaded_model():
    client, _ = _client()
    with client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "7",
        "error": None,
    }


def test_a_service_without_a_model_is_degraded_but_alive():
    client, _ = _client(_broken_loader)
    with client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["model_loaded"] is False
        assert "registry unreachable" in health.json()["error"]
        assert client.get("/model-info").status_code == 503
        body = order_payloads(1)[0]
        assert client.post("/predict", json=body).status_code == 503


def test_model_info_describes_the_served_model():
    client, model = _client()
    with client:
        info = client.get("/model-info").json()
    assert info["model_name"] == "olist-late-delivery-risk"
    assert info["model_version"] == "7"
    assert info["alias"] == "champion"
    assert info["run_id"] == "run-123"
    assert info["feature_version"] == "v1"
    assert info["risk_bands"]["medium"] == pytest.approx(model.bands.medium)
    assert info["risk_bands"]["high"] >= info["risk_bands"]["medium"]
    assert info["metrics"]["backtest_lift_mean"] == 2.0
    assert len(info["feature_columns"]) == 25


def test_predict_returns_probability_level_version_and_explanation():
    client, _ = _client()
    with client:
        body = order_payloads(1)[0]
        response = client.post("/predict", json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["order_id"] == body["order_id"]
    assert 0.0 <= result["late_probability"] <= 1.0
    assert result["risk_level"] in ("low", "medium", "high")
    assert result["model_name"] == "olist-late-delivery-risk"
    assert result["model_version"] == "7"
    assert result["explanation"]["summary"]
    assert result["explanation"]["suggested_action"]


def test_sparse_requests_are_accepted():
    client, _ = _client()
    with client:
        response = client.post("/predict", json={"order_id": "sparse", "features": {}})
    assert response.status_code == 200


def test_invalid_requests_are_rejected_with_422():
    client, _ = _client()
    with client:
        good = order_payloads(1)[0]
        assert client.post("/predict", json={"features": good["features"]}).status_code == 422
        unknown = {**good, "features": {**good["features"], "surprise": 1}}
        assert client.post("/predict", json=unknown).status_code == 422
        wrong = {**good, "features": {**good["features"], "promised_days": "soon"}}
        assert client.post("/predict", json=wrong).status_code == 422


def test_batch_predictions_come_with_a_summary():
    client, _ = _client()
    with client:
        orders = order_payloads(12)
        response = client.post("/predict/batch", json={"orders": orders})
    assert response.status_code == 200
    body = response.json()
    assert [p["order_id"] for p in body["predictions"]] == [o["order_id"] for o in orders]
    summary = body["summary"]
    assert summary["count"] == 12
    assert sum(summary["by_risk_level"].values()) == 12
    mean = sum(p["late_probability"] for p in body["predictions"]) / 12
    assert summary["mean_probability"] == pytest.approx(mean, abs=1e-5)


def test_an_empty_batch_is_rejected():
    client, _ = _client()
    with client:
        assert client.post("/predict/batch", json={"orders": []}).status_code == 422


def test_metrics_count_requests_predictions_and_risk_levels():
    client, _ = _client()
    with client:
        orders = order_payloads(4)
        client.post("/predict", json=orders[0])
        client.post("/predict/batch", json={"orders": orders[1:]})
        text = client.get("/metrics").text
    assert _value(text, 'olist_predictions_total{model_version="7"}') == 4.0
    single = 'olist_http_requests_total{method="POST",path="/predict",status="200"}'
    batch = 'olist_http_requests_total{method="POST",path="/predict/batch",status="200"}'
    assert _value(text, single) == 1.0
    assert _value(text, batch) == 1.0
    levels = sum(
        _value(text, f'olist_prediction_risk_total{{risk_level="{level}"}}')
        for level in ("low", "medium", "high")
    )
    assert levels == 4.0
    assert "olist_http_request_duration_seconds_bucket" in text
    assert "olist_prediction_score_bucket" in text
    assert 'olist_model_info{model_name="olist-late-delivery-risk"' in text


def test_errors_are_counted_and_unknown_paths_do_not_explode_the_labels():
    client, _ = _client()
    with client:
        client.post("/predict", json={"order_id": "x", "features": {"surprise": 1}})
        client.get("/this-path-does-not-exist")
        text = client.get("/metrics").text
    invalid = 'olist_http_errors_total{method="POST",path="/predict",status="422"}'
    unknown = 'olist_http_errors_total{method="GET",path="unmatched",status="404"}'
    assert _value(text, invalid) == 1.0
    assert _value(text, unknown) == 1.0


def test_every_app_has_its_own_metrics():
    first, _ = _client()
    second, _ = _client()
    with first, second:
        first.post("/predict", json=order_payloads(1)[0])
        assert 'olist_predictions_total{model_version="7"} 1.0' in first.get("/metrics").text
        samples = [
            line
            for line in second.get("/metrics").text.splitlines()
            if line.startswith("olist_predictions_total{")
        ]
        assert samples == []


def test_the_openapi_document_lists_the_required_endpoints():
    client, _ = _client()
    with client:
        paths = client.get("/openapi.json").json()["paths"]
    for path in ("/health", "/model-info", "/predict", "/predict/batch", "/metrics"):
        assert path in paths
