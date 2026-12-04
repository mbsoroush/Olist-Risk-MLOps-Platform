from pathlib import Path

import pytest

from olist_risk.mlflow_server import build_server_command
from olist_risk.settings import Settings, SettingsError


def _settings(**extra):
    env = {"POSTGRES_PASSWORD": "s3cret!", "POSTGRES_PORT": "5433", **extra}
    return Settings.from_env(env)


def test_command_uses_the_tracking_port_and_local_artifacts():
    settings = _settings(MLFLOW_TRACKING_URI="http://localhost:5002")
    args, _ = build_server_command(settings, Path("/tmp/artifacts"), "/venv/bin/mlflow")
    assert args[:2] == ["/venv/bin/mlflow", "server"]
    assert args[args.index("--port") + 1] == "5002"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--artifacts-destination") + 1] == "/tmp/artifacts"
    assert "--serve-artifacts" in args


def test_the_password_goes_into_the_environment_not_the_arguments():
    args, env = build_server_command(_settings(), Path("/tmp/a"))
    assert not any("s3cret" in argument for argument in args)
    backend = env["MLFLOW_BACKEND_STORE_URI"]
    assert backend == "postgresql+psycopg2://olist:s3cret%21@localhost:5433/mlflow"


def test_the_backend_database_name_follows_the_settings():
    _, env = build_server_command(_settings(MLFLOW_DB_NAME="tracking"), Path("/tmp/a"))
    assert env["MLFLOW_BACKEND_STORE_URI"].endswith("/tracking")


def test_only_local_http_addresses_are_supported():
    for uri in ("http://mlflow:5000", "https://localhost:5000", "sqlite:///x.db"):
        with pytest.raises(SettingsError, match="local MLflow server"):
            build_server_command(_settings(MLFLOW_TRACKING_URI=uri), Path("/tmp/a"))


def test_a_missing_port_falls_back_to_the_mlflow_default():
    args, _ = build_server_command(
        _settings(MLFLOW_TRACKING_URI="http://127.0.0.1"), Path("/tmp/a")
    )
    assert args[args.index("--port") + 1] == "5000"
