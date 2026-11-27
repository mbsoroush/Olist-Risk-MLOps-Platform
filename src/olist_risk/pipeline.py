"""Framework-free pipeline steps.

These functions depend only on the tiny ``SqlRunner`` protocol, so the same code is called
by the CLI, by tests (with a fake runner) and, later, by Airflow tasks (with a hook adapter).
This module stays free of dataframe, ORM and database-driver imports (a test checks it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from olist_risk.constants import PROCESSED_SCHEMA, PROCESSED_SQL, PROCESSED_TABLES, SCHEMAS_SQL
from olist_risk.sql_files import read_sql
from olist_risk.validation import CheckResult, run_checks

if TYPE_CHECKING:
    from olist_risk.db import SqlRunner


def init_database(runner: SqlRunner) -> None:
    """Create the schemas and the load log (idempotent)."""
    runner.execute_script(read_sql(SCHEMAS_SQL))


def build_processed(runner: SqlRunner) -> None:
    """Rebuild the processed schema from raw."""
    runner.execute_script(read_sql(PROCESSED_SQL))


def processed_row_counts(runner: SqlRunner) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in PROCESSED_TABLES:
        row = runner.fetch_row(f"SELECT count(*) FROM {PROCESSED_SCHEMA}.{table}")
        counts[table] = int(row[0]) if row else 0
    return counts


def validate(runner: SqlRunner) -> list[CheckResult]:
    return run_checks(runner)
