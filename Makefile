PYTHON ?= python

.DEFAULT_GOAL := help
.PHONY: help install lint format test test-db check up down logs psql docker-build doctor \
	ingest process features validate pipeline clean

help:
	@echo "install       install the package and dev tools into the active venv"
	@echo "lint          ruff lint and format check"
	@echo "format        auto-format and auto-fix with ruff"
	@echo "test          unit tests (no database needed)"
	@echo "test-db       integration tests against the separate test database"
	@echo "check         lint + test (what CI runs)"
	@echo "up            start PostgreSQL in Docker"
	@echo "down          stop the stack (data volume is kept)"
	@echo "logs          follow compose logs"
	@echo "psql          open psql in the PostgreSQL container"
	@echo "docker-build  build the application image"
	@echo "doctor        run 'olist-risk doctor' inside the container"
	@echo "ingest        load the Olist CSV files into the raw schema"
	@echo "process       rebuild the processed schema from raw"
	@echo "features      rebuild the feature table from processed"
	@echo "validate      run the data quality checks"
	@echo "pipeline      ingest + process + validate + features in one transaction"
	@echo "clean         remove caches"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	$(PYTHON) -m pytest -m "not integration"

test-db:
	$(PYTHON) -m pytest -m integration

check: lint test

up:
	docker compose up -d postgres

down:
	docker compose down

logs:
	docker compose logs -f

psql:
	docker compose exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

docker-build:
	docker compose build olist-risk

doctor:
	docker compose run --rm olist-risk doctor

ingest:
	olist-risk ingest

process:
	olist-risk build-processed

features:
	olist-risk build-features

validate:
	olist-risk validate

pipeline:
	olist-risk run

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -type d -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
