ARG PYTHON_IMAGE=python:3.11-slim
FROM ${PYTHON_IMAGE}

ARG MLFLOW_VERSION=3.15.2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN pip install "mlflow==${MLFLOW_VERSION}" "psycopg2-binary>=2.9,<3"

RUN useradd --create-home --uid 1000 mlflow \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow

EXPOSE 5000

# The backend store comes from MLFLOW_BACKEND_STORE_URI (set by docker compose).
# Artifacts are proxied through the server, so clients need no access to this volume.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
     "--serve-artifacts", "--artifacts-destination", "/mlflow/artifacts", \
     "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:*"]
