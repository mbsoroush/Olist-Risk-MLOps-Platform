"""Names shared across the project (schemas, environment variables)."""

PROJECT_NAME = "olist-risk-mlops-platform"

RAW_SCHEMA = "raw"
PROCESSED_SCHEMA = "processed"

SCHEMAS_SQL = "001_schemas.sql"
PROCESSED_SQL = "100_build_processed.sql"
FEATURES_SQL = "200_build_features.sql"

FEATURES_SCHEMA = "features"
FEATURE_VERSION = "v1"

PROCESSED_TABLES = (
    "customers",
    "sellers",
    "geolocation_zip",
    "products",
    "product_category_translation",
    "orders",
    "order_items",
    "order_payments",
    "order_reviews",
)

ENV_POSTGRES_HOST = "POSTGRES_HOST"
ENV_POSTGRES_PORT = "POSTGRES_PORT"
ENV_POSTGRES_DB = "POSTGRES_DB"
ENV_POSTGRES_USER = "POSTGRES_USER"
ENV_POSTGRES_PASSWORD = "POSTGRES_PASSWORD"
ENV_POSTGRES_TEST_DB = "POSTGRES_TEST_DB"
ENV_MLFLOW_TRACKING_URI = "MLFLOW_TRACKING_URI"
ENV_MLFLOW_DB_NAME = "MLFLOW_DB_NAME"
ENV_AIRFLOW_DB_NAME = "AIRFLOW_DB_NAME"
ENV_MODEL_ALIAS = "OLIST_MODEL_ALIAS"
ENV_DATA_DIR = "OLIST_DATA_DIR"
ENV_LOG_LEVEL = "OLIST_LOG_LEVEL"

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
MIN_PYTHON = (3, 11)

EXPERIMENT_NAME = "olist-late-delivery-risk"
REGISTERED_MODEL_NAME = "olist-late-delivery-risk"
CHAMPION_ALIAS = "champion"
CANDIDATE_ALIAS = "candidate"
DEFAULT_MLFLOW_URI = "http://localhost:5001"
