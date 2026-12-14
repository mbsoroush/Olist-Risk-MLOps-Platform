PYTHON ?= python

.DEFAULT_GOAL := help
.PHONY: help install lint format test test-db check up down logs psql docker-build doctor \
	ingest process features validate pipeline mlflow-up mlflow-local mlflow-start mlflow-stop train experiment serve api-start api-stop smoke-test monitoring-up monitoring-down traffic dashboard clean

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
	@echo "mlflow-up     start PostgreSQL and the MLflow server (http://localhost:5001)"
	@echo "mlflow-local  run MLflow from the venv (no Docker); keep it running in its own terminal"
	@echo "mlflow-start  run MLflow from the venv in the background (log: data/mlflow-server.log)"
	@echo "mlflow-stop   stop the background MLflow server"
	@echo "train         train models, track them in MLflow, register the champion"
	@echo "experiment    compare model variants on validation and a rolling backtest"
	@echo "serve         run the prediction API on http://127.0.0.1:8000"
	@echo "api-start     run the API in the background on all interfaces (log: data/api.log)"
	@echo "api-stop      stop the background API"
	@echo "monitoring-up start Prometheus (9090) and Grafana (3001) in Docker"
	@echo "monitoring-down stop Prometheus and Grafana"
	@echo "traffic       send real orders to the API so the dashboard has data (DRIFT=0.5 shifts inputs)"
	@echo "dashboard     regenerate the Grafana dashboard JSON"
	@echo "smoke-test    call the running API with a real order and check the answer"
	@echo "clean         remove caches"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev,train,notebook,serve]"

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

mlflow-up:
	docker compose up -d --wait postgres
	olist-risk mlflow-db-init
	docker compose up -d --build --wait mlflow

mlflow-local:
	olist-risk mlflow-serve

mlflow-start:
	nohup olist-risk mlflow-serve > data/mlflow-server.log 2>&1 &
	@echo "MLflow is starting; log: data/mlflow-server.log (give it about 10 seconds)"

mlflow-stop:
	-pkill -f "mlflow server --host 127.0.0.1"

train:
	olist-risk train

experiment:
	olist-risk experiment

serve:
	olist-risk serve

smoke-test:
	olist-risk smoke-test

api-start:
	nohup olist-risk serve --host 0.0.0.0 > data/api.log 2>&1 &
	@echo "API is starting; log: data/api.log (give it about 10 seconds)"

api-stop:
	-pkill -f "olist-risk serve"

monitoring-up:
	docker compose --profile monitoring up -d prometheus grafana
	@echo "Grafana http://localhost:3001  Prometheus http://localhost:9090"

monitoring-down:
	docker compose --profile monitoring stop prometheus grafana

traffic:
	olist-risk traffic --count 300 --rate 10 --drift $(or $(DRIFT),0)

dashboard:
	olist-risk build-dashboard

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -type d -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
