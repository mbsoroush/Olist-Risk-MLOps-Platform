# Olist Risk MLOps Platform

An end-to-end MLOps project that predicts the **risk that an Olist order is delivered late**,
built as a software-engineering-style repository: Python packages instead of notebooks,
tests, CI, Docker Compose, and configuration from the environment.

> Status: work in progress. See the table below.

## Problem

For each order, estimate the probability that the actual delivery date will be later than the
estimated delivery date, **using only information available at decision time**
(see "Design decisions").

## Roadmap and status

| Part | Scope | Status |
|------|-------|--------|
| 0 | Foundation: repo layout, tooling, CI, Docker Compose skeleton | done |
| 1 | Data layer: CSV to PostgreSQL, `raw` vs `processed` schemas, validation | done |
| 2 | Reproducible feature table (leakage-safe) | done |
| 3a | Modeling and MLflow: baseline, LightGBM, evaluation, model registry | done |
| 3b | Drift analysis, model variants, rolling backtest, notebooks | done |
| 3c | PyTorch entity-embedding MLP, compared in the same MLflow experiment | planned |
| 4 | Prediction service (FastAPI): `/health`, `/model-info`, `/predict`, `/predict/batch`, `/metrics` | done |
| 5 | Monitoring: Prometheus, alert rules, Grafana dashboard, traffic and drift simulator | done |
| 6 | Airflow DAG: load, features, train, register, API smoke test | planned |
| 7 | Documentation, report, screenshots, release | planned |

## Quickstart

Requirements: Python 3.11, Docker Desktop, make.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install
cp .env.example .env
make check
```

Start PostgreSQL and verify the stack:

```bash
make up
make doctor
```

`make help` lists all targets.

### Load the data (Part 1)

Download the Olist dataset from Kaggle (`olistbr/brazilian-ecommerce`), unzip the nine CSV
files into `data/raw/`, then:

```bash
make pipeline
```

This runs, in one transaction: create schemas, load the CSVs into `raw`, rebuild `processed`,
run the data quality checks and, if they pass, build the feature table. The steps are also
available one by one:
`olist-risk db-init | ingest | build-processed | validate | build-features`.

Integration tests (real PostgreSQL, separate `olist_test` database):

```bash
make test-db
```

### Train and track models (Part 3a)

```bash
make install
make mlflow-up
make train
```

`make mlflow-up` starts PostgreSQL and an MLflow server (http://localhost:5001) whose runs are
stored in a separate `mlflow` database. `make train` trains the baseline and LightGBM,
logs everything to MLflow, picks the champion on validation, evaluates it once on the test split
and registers it with the alias `champion`. On macOS, LightGBM needs `brew install libomp`.
If Docker images cannot be pulled on your network, use `make mlflow-start` (background, stop it
with `make mlflow-stop`) or `make mlflow-local` (foreground, in a separate terminal) instead of
`make mlflow-up`: they serve MLflow from the virtual environment with the same Postgres backend. Set `MLFLOW_PORT` and `MLFLOW_TRACKING_URI` in `.env` if the default port is
taken by another project.
### Understand and improve the model (Part 3b)

```bash
olist-risk variants
make experiment
```

`make experiment` compares model variants on validation and on a rolling backtest (train before
each month, evaluate on that month); every variant is an MLflow run. Notebooks in `notebooks/`
(select the `.venv` kernel in VS Code) show the drift analysis and let you try your own ideas.
Then `olist-risk train --model <variant>` trains and registers the winner.
Details: [docs/modeling.md](docs/modeling.md).

### Serve the model (Part 4)

```bash
make serve
make smoke-test
```

`make serve` runs the API on http://127.0.0.1:8000 with the model that carries the `champion`
alias in MLflow; `make smoke-test` calls it with a real order and checks the answer.
Details and the metric list: [docs/api.md](docs/api.md).

### Monitor it (Part 5)

```bash
make api-start
make monitoring-up
make traffic
```

Grafana runs on http://localhost:3001 and Prometheus on http://localhost:9090. The dashboard
(requests, errors, latency, risk levels, drift signals) is provisioned from code. `make traffic
DRIFT=0.6` shifts the inputs to show drift. Details: [docs/monitoring.md](docs/monitoring.md).

## Layout

```text
src/olist_risk/      package: settings, CLI, db access, pipeline steps, validation
src/olist_risk/ingest/   raw table specs and the COPY loader
src/olist_risk/training/ models, evaluation, MLflow tracking and the training flow
src/olist_risk/serving/  prediction API: scoring, risk levels, explanations, metrics
src/olist_risk/monitoring/ the Grafana dashboard as code
monitoring/         Prometheus config and alerts, Grafana provisioning and dashboard JSON
docker/mlflow/       image for the MLflow tracking server
notebooks/           read-only notebooks: drift and errors, experiments
src/olist_risk/sql/      numbered SQL files (single source of truth for CLI, tests, DAGs)
tests/               unit tests (fast, no database)
tests/integration/   integration tests against the separate test database
docker/postgres/     PostgreSQL init scripts (creates the separate test database)
.github/workflows/   GitHub Actions CI
.gitlab-ci.yml       GitLab CI (same checks, via the same make targets)
```

## Design decisions

- **Decision time.** The model may only use data known when the order is placed or approved.
  Review data and actual delivery timestamps are produced later, so they are leakage and are
  excluded from features. This rule is enforced by tests in the feature part.
- **Config from the environment.** No secrets in code. `.env` is gitignored and never overrides
  real environment variables. A test checks that no credentials are hardcoded.
- **Separate test database.** Integration tests run against `POSTGRES_TEST_DB`, never the real
  database; the settings code refuses to use the same name for both.
- **Thin CI.** GitHub Actions and GitLab CI both call the same `make` targets, so the logic lives
  in one place.
- **Pure functions, I/O at the edges.** Cleaning, features and validation are plain functions
  that can be unit-tested without a database or network.

## Data layer

- **raw** is a faithful copy of each CSV: every column is text, nothing is cleaned or dropped,
  and each load is recorded in `raw.load_log` with the file's SHA-256 (lineage).
- **processed** is derived from raw and rebuilt from scratch each time: typed columns, trimmed
  text, empty strings as NULL, zip prefixes padded to 5 digits (the source loses leading zeros),
  the misspelled `*_lenght` columns renamed, and the 1M-row geolocation file reduced to one
  median centroid per zip prefix (points outside Brazil are ignored).
- Primary keys are enforced; referential problems and known data quirks are reported by
  `olist-risk validate` (errors fail the run, warnings are documented quirks).
- Reviews are loaded but written after delivery, so they are never used as features.

## Feature table (Part 2)

`features.order_features` has one row per order with at least one item, built by
`src/olist_risk/sql/200_build_features.sql`. The column contract lives in
`src/olist_risk/features.py`; see [docs/feature_dictionary.md](docs/feature_dictionary.md).

- **Decision time** is the purchase timestamp: only checkout-time information is used.
- **Label:** late means the delivery date is after the estimated delivery date, compared by
  calendar date (the estimate is stored as midnight). Only delivered orders have a label.
- **Seller history** (late rate, delay, volume) uses only orders delivered strictly before the
  order's purchase time (point-in-time).
- **Split** is by purchase date, never random: train before 2018-04-01, validation until
  2018-06-01, test after.
- **Leakage is tested**: a static test confines outcome columns to marked SQL blocks, and an
  integration test proves features do not change when later outcomes change.

## Development-only caveats

The Compose stack is meant for local development: default credentials from `.env.example`
(`change-me`) are placeholders and must not be used anywhere shared.

## Data

Brazilian E-Commerce Public Dataset by Olist (Kaggle), licensed CC BY-NC-SA 4.0. Raw files are
not committed; place them under `data/` (gitignored). Attribution: Olist and Andre Sionek.

## License

To be decided before the first public release. Note that the dataset license is non-commercial.
