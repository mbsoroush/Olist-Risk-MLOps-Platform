# Prediction API (Part 4)

A FastAPI service that scores orders at checkout. It loads the model that carries the
`champion` alias in the MLflow registry, so promoting a model in MLflow changes what is served
(restart the service to pick it up).

## Run it

```bash
make mlflow-start
make serve
```

Open http://127.0.0.1:8000/docs for the interactive documentation. In another terminal:

```bash
make smoke-test
```

The smoke test takes the most recent order from the feature table, calls the API and checks the
answer. Container version: `docker compose --profile api up -d --build api` (VPN on for the
build; the container reaches a host-side MLflow through `host.docker.internal`).

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | 200 when a model is loaded, 503 otherwise (with the load error) |
| `GET /model-info` | model name, version, alias, run id, variant, risk bands, training metrics, feature list |
| `POST /predict` | score one order |
| `POST /predict/batch` | score up to 1000 orders; adds a summary (count, mean probability, orders per risk level) |
| `GET /metrics` | Prometheus metrics |

## Request

All 25 feature fields are optional (gaps are imputed by the model), types are checked and unknown
fields are rejected with 422. The fields are generated from `src/olist_risk/features.py`.

```json
{
  "order_id": "demo-0001",
  "features": {
    "promised_days": 21, "distance_km": 540, "freight_total": 21.4,
    "seller_state": "SP", "customer_state": "RJ", "category": "health_beauty"
  }
}
```

## Response

```json
{
  "order_id": "demo-0001",
  "late_probability": 0.0912,
  "risk_level": "medium",
  "model_name": "olist-late-delivery-risk",
  "model_version": "4",
  "explanation": {
    "summary": "Estimated 9.1% chance of a late delivery (risk: medium). Main drivers: distance_km, freight_total.",
    "suggested_action": "Monitor the order and warn the customer early if the seller has not handed it to the carrier by the hand-off deadline.",
    "drivers": [{"feature": "distance_km", "contribution": 0.21, "value": 540}]
  }
}
```

## Risk levels

Cut-offs are logged with the model at training time (`risk_bands` in `<variant>_threshold.json`):
**medium** from the decision threshold chosen on validation, **high** from the score of the
riskiest 10% of validation orders. Models trained before bands were logged fall back to the
threshold (`/model-info` shows `"derived": true`).

## Explanations

For a linear model (the current champion) the contribution of every feature to the score is exact,
so the three features pushing the score up the most are named. Tree models get the risk level and
the suggested action without drivers.

## Prometheus metrics

| Metric | Meaning |
|---|---|
| `olist_http_requests_total{method,path,status}` | requests |
| `olist_http_errors_total{method,path,status}` | responses with status 400 and above |
| `olist_http_request_duration_seconds` | latency histogram |
| `olist_predictions_total{model_version}` | orders scored |
| `olist_prediction_risk_total{risk_level}` | orders per risk level |
| `olist_prediction_score` | histogram of predicted probabilities (drift signal) |
| `olist_input_missing_share` | share of missing input features per request (data quality) |
| `olist_model_info{model_name,model_version,variant}` | the model being served |

The `path` label is the route template, never the raw URL, so label cardinality stays bounded.

## Design notes

- The service never queries the database: requests carry the features. Training and serving stay
  separate, and the same feature contract guards both.
- The HTTP layer is thin; scoring, risk levels and explanations are plain functions with their own
  tests, and the app is built by `create_app(loader)` so tests serve a model without MLflow.
- The scikit-learn flavour is loaded and `predict_proba` is called explicitly: a generic MLflow
  `pyfunc` load would return class labels instead of probabilities.
