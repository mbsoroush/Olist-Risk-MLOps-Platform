"""Runtime configuration read from the environment.

Design rules:
- Everything comes from environment variables; nothing secret lives in code.
- A local ``.env`` file is loaded optionally and never overrides real variables.
- ``Settings.from_env`` takes an injectable mapping so tests need no global state.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import quote

from olist_risk import constants as c


class SettingsError(ValueError):
    """Raised when configuration is missing or invalid."""


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines. Inline comments are not supported on purpose."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def load_dotenv(
    path: Path | str = ".env",
    environ: MutableMapping[str, str] | None = None,
) -> list[str]:
    """Load a .env file into ``environ`` without overriding existing variables.

    Returns the names of the variables that were actually set.
    """
    target = os.environ if environ is None else environ
    file = Path(path)
    if not file.is_file():
        return []
    loaded: list[str] = []
    for key, value in parse_dotenv(file.read_text(encoding="utf-8")).items():
        if key not in target:
            target[key] = value
            loaded.append(key)
    return loaded


@dataclass(frozen=True)
class DatabaseSettings:
    host: str = "localhost"
    port: int = 5432
    name: str = "olist"
    user: str = "olist"
    password: str | None = field(default=None, repr=False)
    test_name: str = "olist_test"

    def connection_url(self, database: str | None = None, driver: str = "postgresql") -> str:
        """URL for ``database`` (default: the main one) on this server."""
        if not self.password:
            raise SettingsError(f"{c.ENV_POSTGRES_PASSWORD} is not set (see .env.example).")
        user = quote(self.user, safe="")
        password = quote(self.password, safe="")
        target = database or self.name
        return f"{driver}://{user}:{password}@{self.host}:{self.port}/{target}"

    def masked_url(self) -> str:
        return f"postgresql://{self.user}:***@{self.host}:{self.port}/{self.name}"

    def for_tests(self) -> DatabaseSettings:
        """Settings that point at the separate test database, never the real one."""
        if self.test_name == self.name:
            raise SettingsError(
                f"{c.ENV_POSTGRES_TEST_DB} must differ from {c.ENV_POSTGRES_DB}; "
                "integration tests must never touch the real database."
            )
        return replace(self, name=self.test_name)


@dataclass(frozen=True)
class Settings:
    database: DatabaseSettings
    data_dir: Path
    log_level: str
    mlflow_tracking_uri: str = c.DEFAULT_MLFLOW_URI
    mlflow_db_name: str = "mlflow"
    airflow_db_name: str = "airflow"
    model_alias: str = c.CHAMPION_ALIAS

    @property
    def raw_dir(self) -> Path:
        """Folder that holds the original Olist CSV files."""
        return self.data_dir / "raw"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ

        port_raw = env.get(c.ENV_POSTGRES_PORT, "5432")
        try:
            port = int(port_raw)
        except ValueError as exc:
            raise SettingsError(
                f"{c.ENV_POSTGRES_PORT} must be an integer, got {port_raw!r}."
            ) from exc
        if not 1 <= port <= 65535:
            raise SettingsError(f"{c.ENV_POSTGRES_PORT} out of range: {port}.")

        level = env.get(c.ENV_LOG_LEVEL, "INFO").upper()
        if level not in c.LOG_LEVELS:
            raise SettingsError(f"{c.ENV_LOG_LEVEL} must be one of {c.LOG_LEVELS}, got {level!r}.")

        database = DatabaseSettings(
            host=env.get(c.ENV_POSTGRES_HOST, "localhost"),
            port=port,
            name=env.get(c.ENV_POSTGRES_DB, "olist"),
            user=env.get(c.ENV_POSTGRES_USER, "olist"),
            password=env.get(c.ENV_POSTGRES_PASSWORD) or None,
            test_name=env.get(c.ENV_POSTGRES_TEST_DB, "olist_test"),
        )
        return cls(
            database=database,
            data_dir=Path(env.get(c.ENV_DATA_DIR, "data")),
            log_level=level,
            mlflow_tracking_uri=env.get(c.ENV_MLFLOW_TRACKING_URI, c.DEFAULT_MLFLOW_URI),
            mlflow_db_name=env.get(c.ENV_MLFLOW_DB_NAME, "mlflow"),
            airflow_db_name=env.get(c.ENV_AIRFLOW_DB_NAME, "airflow"),
            model_alias=env.get(c.ENV_MODEL_ALIAS, c.CHAMPION_ALIAS),
        )
