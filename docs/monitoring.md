# Monitoring (Part 5)

Prometheus scrapes the prediction API every 5 seconds; Grafana draws the dashboard; alert rules
say when something needs attention. Everything is configuration in `monitoring/`, and the
dashboard is generated from `src/olist_risk/monitoring/dashboard.py`.

## Run it

```bash
make mlflow-start
make api-start
make monitoring-up
make traffic
```

- Grafana: http://localhost:3001 (opens the dashboard; viewer access needs no login, the admin
  user is `admin` with the password from `GRAFANA_ADMIN_PASSWORD`, development only).
- Prometheus: http://localhost:9090 (`/targets` shows whether the API is scraped, `/alerts`
  shows the rules).
- `make api-start` binds the API to all interfaces so the Prometheus container can reach it
  (`host.docker.internal:8000`). Stop things with `make api-stop` and `make monitoring-down`.
- The Prometheus and Grafana images are pinned by digest in `docker-compose.yml`; pulling them
  needs the VPN on the first time only.

## Traffic and drift demo

`make traffic` replays 300 real orders from the test split at 10 per second. To see what drift
looks like, shift a share of the orders to look harder (farther, dearer freight, tighter promise,
flaky seller history, a few missing inputs):

```bash
make traffic DRIFT=0.6
```

The "share of high-risk predictions" panel rises above the 10% the model was calibrated for, the
mean predicted probability climbs, the missing-inputs panel moves, and after about 10 minutes the
`RiskDistributionDrift` alert shows in Prometheus (`/alerts`).

## Panels

| Panel | Question it answers |
|---|---|
| API status, Model served | is the service up, and which model version is it serving? |
| Requests, Error rate, Errors per second | is traffic normal, and do requests fail? |
| Prediction latency p50/p95/p99 | is it fast enough? |
| Risk level distribution, Orders per minute by risk level | what is the model saying? |
| Share of high-risk predictions | does the output match what training expected (about 10%)? |
| Predicted probability mean and p90 | are scores drifting? |
| Missing input features | is the data feeding the model getting worse? |

## Alert rules (`monitoring/prometheus/alerts.yml`)

`ApiDown`, `HighErrorRate` (above 5%), `SlowPredictions` (p95 above 500 ms),
`RiskDistributionDrift` (high-risk share above 25% with enough traffic) and
`InputDataQualityDrop` (more than 30% of features missing). There is no Alertmanager: rules fire
in the Prometheus UI, which is enough to show the mechanism.

## Checks

Tests verify that every series used by the dashboard and the alerts is exposed by the API
(`src/olist_risk/serving/metric_names.py`), that the committed dashboard JSON equals what the
builder produces (`olist-risk build-dashboard --check`), and that the Compose services mount only
files that exist and are pinned by digest.
