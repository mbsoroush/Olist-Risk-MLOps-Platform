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
| 1 | Data layer: CSV to PostgreSQL, `raw` vs `processed` schemas | planned |
| 2 | Reproducible feature table (leakage-safe) | planned |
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

## Layout

```text
src/olist_risk/      package (settings, CLI; more modules arrive part by part)
tests/               unit tests (integration tests use a separate database)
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

## Development-only caveats

The Compose stack is meant for local development: default credentials from `.env.example`
(`change-me`) are placeholders and must not be used anywhere shared.

## Data

Brazilian E-Commerce Public Dataset by Olist (Kaggle), licensed CC BY-NC-SA 4.0. Raw files are
not committed; place them under `data/` (gitignored). Attribution: Olist and Andre Sionek.

## License

To be decided before the first public release. Note that the dataset license is non-commercial.
