"""Run the MLflow tracking server straight from the virtual environment.

This is the fallback for machines where Docker images cannot be pulled. It uses the same
PostgreSQL (database ``mlflow``) as the containerised server. Stdlib only.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from olist_risk.settings import Settings, SettingsError

LOCAL_HOSTS = ("localhost", "127.0.0.1")


def build_server_command(
    settings: Settings,
    artifacts_dir: Path,
    executable: str = "mlflow",
) -> tuple[list[str], dict[str, str]]:
    """The ``mlflow server`` command line and the extra environment it needs.

    The database password travels in the environment (``MLFLOW_BACKEND_STORE_URI``), never
    in the argument list, where other users could see it with ``ps``.
    """
    parsed = urlparse(settings.mlflow_tracking_uri)
    if parsed.scheme != "http" or parsed.hostname not in LOCAL_HOSTS:
        raise SettingsError(
            "a local MLflow server needs MLFLOW_TRACKING_URI like http://localhost:5002, "
            f"got {settings.mlflow_tracking_uri!r}"
        )
    args = [
        executable,
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        str(parsed.port or 5000),
        "--serve-artifacts",
        "--artifacts-destination",
        str(artifacts_dir),
        "--allowed-hosts",
        "localhost:*,127.0.0.1:*,host.docker.internal:*",
    ]
    # MLflow's SQL store is built and tested with psycopg2. SQLAlchemy 2.1 made psycopg 3 the
    # default driver for plain postgresql:// URLs, and with it MLflow's model-version queries
    # fail with a type error, so the driver is named explicitly.
    backend = settings.database.connection_url(
        settings.mlflow_db_name, driver="postgresql+psycopg2"
    )
    return args, {"MLFLOW_BACKEND_STORE_URI": backend}
