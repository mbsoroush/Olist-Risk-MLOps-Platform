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
| 3 | Modeling and MLflow tracking (baseline, gradient boosting, PyTorch MLP) | planned |
| 4 | Airflow DAG: load, features, train, register, API smoke test | planned |
| 5 | FastAPI service: `/health`, `/model-info`, `/predict`, `/metrics` | planned |
| 6 | Monitoring: Prometheus metrics and Grafana dashboard | planned |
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

## Layout

```text
src/olist_risk/      package: settings, CLI, db access, pipeline steps, validation
src/olist_risk/ingest/   raw table specs and the COPY loader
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
