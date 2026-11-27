"""Access to the packaged ``.sql`` files (single source of truth for CLI, tests and DAGs)."""

from __future__ import annotations

from importlib.resources import files
from importlib.resources.abc import Traversable


def sql_dir() -> Traversable:
    return files("olist_risk") / "sql"


def list_sql_files() -> list[str]:
    return sorted(item.name for item in sql_dir().iterdir() if item.name.endswith(".sql"))


def read_sql(name: str) -> str:
    return (sql_dir() / name).read_text(encoding="utf-8")
