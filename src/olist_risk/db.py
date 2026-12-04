"""Database access: a tiny runner protocol plus the psycopg-backed implementation.

``psycopg`` is imported lazily so that code which only needs the ``SqlRunner`` protocol
(orchestration, validation, unit tests with fakes) works without the driver installed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol

from olist_risk.settings import DatabaseSettings
from olist_risk.sql_utils import split_statements


class DatabaseError(RuntimeError):
    """A database problem (connection, SQL error) with a readable message."""


class SqlRunner(Protocol):
    """The only database surface that orchestration code depends on."""

    def execute_script(self, sql: str) -> None: ...

    def fetch_row(self, sql: str) -> tuple[Any, ...] | None: ...


class PsycopgRunner:
    """``SqlRunner`` on top of an open psycopg connection."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def execute_script(self, sql: str) -> None:
        with self._conn.cursor() as cur:
            for statement in split_statements(sql):
                cur.execute(statement)

    def fetch_row(self, sql: str) -> tuple[Any, ...] | None:
        with self._conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchone()


@contextmanager
def connect(db: DatabaseSettings) -> Iterator[Any]:
    """Open a connection; commit on success, roll back on error, always close.

    psycopg errors are re-raised as ``DatabaseError`` with a readable message.
    """
    url = db.connection_url()
    import psycopg

    try:
        with psycopg.connect(url) as conn:
            yield conn
    except psycopg.Error as exc:
        raise DatabaseError(str(exc).strip()) from exc


_DATABASE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def validate_database_name(name: str) -> str:
    """Only plain identifiers are accepted as database names."""
    if not _DATABASE_NAME.match(name):
        raise DatabaseError(f"invalid database name {name!r}: use letters, digits and underscores")
    return name


def ensure_database(db: DatabaseSettings, name: str) -> bool:
    """Create database ``name`` on the same server if it does not exist yet.

    Returns True if it was created, False if it already existed.
    """
    validate_database_name(name)
    url = db.connection_url()
    import psycopg
    from psycopg import sql

    try:
        with psycopg.connect(url, autocommit=True) as conn:
            exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))
            if exists.fetchone():
                return False
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
            return True
    except psycopg.Error as exc:
        raise DatabaseError(str(exc).strip()) from exc
