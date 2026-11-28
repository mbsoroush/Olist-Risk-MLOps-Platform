"""Framework-free pipeline steps.

These functions depend only on the tiny ``SqlRunner`` protocol, so the same code is called
by the CLI, by tests (with a fake runner) and, later, by Airflow tasks (with a hook adapter).
This module stays free of dataframe, ORM and database-driver imports (a test checks it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from olist_risk.constants import (
    FEATURES_SCHEMA,
    FEATURES_SQL,
    PROCESSED_SCHEMA,
    PROCESSED_SQL,
    PROCESSED_TABLES,
    SCHEMAS_SQL,
)
from olist_risk.features import SPLITS
from olist_risk.sql_files import read_sql
from olist_risk.validation import CHECKS, FEATURE_CHECKS, CheckResult, run_checks

if TYPE_CHECKING:
    from olist_risk.db import SqlRunner


@dataclass(frozen=True)
class SplitSummary:
    split: str
    rows: int
    labeled: int
    late_rate: float | None


def init_database(runner: SqlRunner) -> None:
    """Create the schemas and the load log (idempotent)."""
    runner.execute_script(read_sql(SCHEMAS_SQL))


def build_processed(runner: SqlRunner) -> None:
    """Rebuild the processed schema from raw."""
    runner.execute_script(read_sql(PROCESSED_SQL))


def build_features(runner: SqlRunner) -> None:
    """Rebuild the feature table from processed."""
    runner.execute_script(read_sql(FEATURES_SQL))


def processed_row_counts(runner: SqlRunner) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in PROCESSED_TABLES:
        row = runner.fetch_row(f"SELECT count(*) FROM {PROCESSED_SCHEMA}.{table}")
        counts[table] = int(row[0]) if row else 0
    return counts


def feature_summary(runner: SqlRunner) -> list[SplitSummary]:
    """Row counts and late rate of the feature table, per split."""
    summaries: list[SplitSummary] = []
    for split in SPLITS:
        row = runner.fetch_row(
            "SELECT count(*), count(label_is_late), avg(label_is_late::double precision) "
            f"FROM {FEATURES_SCHEMA}.order_features WHERE split = '{split}'"
        )
        rows, labeled, rate = row if row else (0, 0, None)
        summaries.append(
            SplitSummary(
                split=split,
                rows=int(rows),
                labeled=int(labeled),
                late_rate=None if rate is None else float(rate),
            )
        )
    return summaries


def features_table_exists(runner: SqlRunner) -> bool:
    row = runner.fetch_row(f"SELECT to_regclass('{FEATURES_SCHEMA}.order_features') IS NOT NULL")
    return bool(row and row[0])


def validate(runner: SqlRunner, include_features: bool | None = None) -> list[CheckResult]:
    """Run the data checks; feature checks are included when the feature table exists.

    Pass ``include_features`` explicitly to override the automatic detection.
    """
    if include_features is None:
        include_features = features_table_exists(runner)
    return run_checks(runner, CHECKS + FEATURE_CHECKS if include_features else CHECKS)
