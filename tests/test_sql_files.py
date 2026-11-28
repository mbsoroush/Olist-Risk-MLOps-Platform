"""Static consistency checks between the SQL files, the table specs and the constants."""

import re

from olist_risk.constants import PROCESSED_SQL, PROCESSED_TABLES, SCHEMAS_SQL
from olist_risk.ingest.specs import RAW_TABLES
from olist_risk.sql_files import list_sql_files, read_sql
from olist_risk.sql_utils import split_statements
from olist_risk.validation import CHECKS, FEATURE_CHECKS


def test_the_expected_sql_files_are_packaged():
    names = list_sql_files()
    assert SCHEMAS_SQL in names
    assert PROCESSED_SQL in names
    assert names == sorted(names)


def test_every_sql_file_splits_into_statements():
    for name in list_sql_files():
        assert split_statements(read_sql(name)), name


def test_processed_build_creates_exactly_the_declared_tables():
    created = re.findall(r"CREATE TABLE processed\.(\w+)", read_sql(PROCESSED_SQL))
    assert sorted(created) == sorted(PROCESSED_TABLES)


def test_every_raw_table_is_read_by_the_processed_build():
    sql = read_sql(PROCESSED_SQL)
    for spec in RAW_TABLES:
        assert f"FROM raw.{spec.name};" in sql or f"FROM raw.{spec.name}\n" in sql, spec.name


def test_processed_build_only_reads_known_raw_tables():
    known = {spec.name for spec in RAW_TABLES}
    used = set(re.findall(r"raw\.(\w+)", read_sql(PROCESSED_SQL)))
    assert used <= known


def test_processed_build_is_a_full_rebuild():
    sql = read_sql(PROCESSED_SQL)
    assert "DROP SCHEMA IF EXISTS processed CASCADE" in sql
    assert "CREATE SCHEMA processed" in sql


def test_schema_script_is_idempotent_and_creates_the_load_log():
    sql = read_sql(SCHEMAS_SQL)
    assert "CREATE SCHEMA IF NOT EXISTS raw" in sql
    assert "CREATE SCHEMA IF NOT EXISTS processed" in sql
    assert "CREATE TABLE IF NOT EXISTS raw.load_log" in sql


def test_validation_only_references_tables_that_exist():
    processed = set(PROCESSED_TABLES)
    raw = {spec.name for spec in RAW_TABLES}
    features = {"order_features"}
    for check in CHECKS + FEATURE_CHECKS:
        assert set(re.findall(r"processed\.(\w+)", check.sql)) <= processed, check.name
        assert set(re.findall(r"raw\.(\w+)", check.sql)) <= raw, check.name
        assert set(re.findall(r"features\.(\w+)", check.sql)) <= features, check.name


# Source columns the processed layer drops on purpose (messy free-text duplicates).
DROPPED_ON_PURPOSE = {"geolocation_city", "geolocation_state"}


def test_every_raw_column_is_used_or_deliberately_dropped():
    sql = read_sql(PROCESSED_SQL)
    for spec in RAW_TABLES:
        for column in spec.columns:
            if column in DROPPED_ON_PURPOSE:
                assert column not in sql, f"{column} is listed as dropped but is used"
            else:
                assert column in sql, f"{spec.name}.{column} is never used by the build"
