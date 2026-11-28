"""Unit tests for the feature contract and the static leakage guards on the feature SQL."""

import re

import pytest

from olist_risk import features as f
from olist_risk.constants import FEATURE_VERSION, FEATURES_SQL
from olist_risk.sql_files import read_sql
from olist_risk.sql_utils import split_statements

OUTCOME_BLOCK = re.compile(r"-- OUTCOME-BEGIN.*?-- OUTCOME-END", re.DOTALL)


def test_declared_columns_are_unique_and_groups_do_not_overlap():
    assert len(set(f.ALL_COLUMNS)) == len(f.ALL_COLUMNS)
    groups = [
        set(f.IDENTIFIER_COLUMNS),
        set(f.META_COLUMNS),
        set(f.LABEL_COLUMNS),
        set(f.FEATURE_COLUMNS),
    ]
    assert sum(len(group) for group in groups) == len(set().union(*groups))


def test_the_target_is_a_label_and_never_a_feature():
    assert f.TARGET in f.LABEL_COLUMNS
    assert f.TARGET not in f.FEATURE_COLUMNS


def test_declared_features_pass_the_leakage_guard():
    f.assert_no_leakage(f.FEATURE_COLUMNS)


def test_leakage_guard_rejects_outcome_and_bookkeeping_columns():
    for column in (
        "label_is_late",
        "label_delay_days",
        "delivered_customer_ts",
        "order_delivered_carrier_date",
        "review_score",
        "order_approved_at",
        "order_status",
        "purchase_ts",
        "split",
        "order_id",
    ):
        with pytest.raises(f.LeakageError):
            f.assert_no_leakage([column])


def test_leakage_guard_rejects_undeclared_columns():
    with pytest.raises(f.LeakageError, match="not a declared feature"):
        f.assert_no_leakage(["mystery_column"])


def test_split_names_and_boundaries_are_ordered():
    assert f.SPLITS == ("train", "validation", "test")
    assert list(f.SPLIT_BOUNDARIES) == sorted(f.SPLIT_BOUNDARIES)


def test_feature_sql_splits_into_statements_and_never_drops_the_schema():
    sql = read_sql(FEATURES_SQL)
    assert split_statements(sql)
    assert "DROP SCHEMA" not in sql


def test_feature_sql_produces_every_declared_column():
    sql = read_sql(FEATURES_SQL)
    for column in f.ALL_COLUMNS:
        assert re.search(rf"\b{column}\b", sql), column


def test_feature_sql_reads_only_processed_data_and_never_reviews_or_carrier_data():
    sql = read_sql(FEATURES_SQL)
    assert "raw." not in sql
    for forbidden in ("order_reviews", "delivered_carrier_ts", "approved_ts", "review_"):
        assert forbidden not in sql, forbidden


def test_outcome_columns_are_confined_to_the_marked_blocks():
    sql = read_sql(FEATURES_SQL)
    assert sql.count("-- OUTCOME-BEGIN") == sql.count("-- OUTCOME-END") == 2
    outside = OUTCOME_BLOCK.sub("", sql)
    assert "delivered_customer_ts" not in outside
    assert "order_status" not in outside


def test_seller_history_is_joined_point_in_time():
    sql = read_sql(FEATURES_SQL)
    assert "h.delivered_ts < b.purchase_ts" in sql
    assert "h.order_id <> b.order_id" in sql


def test_label_is_defined_on_calendar_dates():
    sql = read_sql(FEATURES_SQL)
    assert "o.delivered_customer_ts::date > o.estimated_delivery_ts::date" in sql


def test_feature_version_in_sql_matches_the_constant():
    sql = read_sql(FEATURES_SQL)
    assert f"Feature version: {FEATURE_VERSION}" in sql
    assert f"'{FEATURE_VERSION}'," in sql


def test_split_boundaries_in_sql_match_the_constants():
    sql = read_sql(FEATURES_SQL)
    assert re.findall(r"timestamp '(\d{4}-\d{2}-\d{2})'", sql) == list(f.SPLIT_BOUNDARIES)
    for split in f.SPLITS:
        assert f"'{split}'" in sql
