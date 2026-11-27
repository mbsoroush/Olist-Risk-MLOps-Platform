import pytest

from olist_risk.ingest.specs import (
    RAW_TABLES,
    get_spec,
    raw_copy_sql,
    raw_create_sql,
    raw_drop_sql,
)


def test_all_nine_olist_files_are_covered():
    assert len(RAW_TABLES) == 9
    assert len({spec.name for spec in RAW_TABLES}) == 9
    assert len({spec.filename for spec in RAW_TABLES}) == 9


def test_columns_are_unique_within_each_table():
    for spec in RAW_TABLES:
        assert len(set(spec.columns)) == len(spec.columns), spec.name


def test_raw_create_sql_makes_every_column_text():
    for spec in RAW_TABLES:
        sql = raw_create_sql(spec)
        assert sql.startswith(f"CREATE TABLE raw.{spec.name} (")
        for column in spec.columns:
            assert f"    {column} text" in sql
        assert sql.count(" text") == len(spec.columns)


def test_raw_copy_sql_lists_columns_and_skips_the_header():
    sql = raw_copy_sql(get_spec("orders"))
    assert sql.startswith("COPY raw.orders (order_id, customer_id,")
    assert "FORMAT csv" in sql
    assert "HEADER true" in sql
    assert "UTF8" in sql


def test_raw_drop_sql():
    assert raw_drop_sql(get_spec("sellers")) == "DROP TABLE IF EXISTS raw.sellers"


def test_products_keep_the_original_misspelled_columns():
    columns = get_spec("products").columns
    assert "product_name_lenght" in columns
    assert "product_description_lenght" in columns


def test_unknown_table_is_rejected_with_a_helpful_message():
    with pytest.raises(KeyError, match="known:"):
        get_spec("nope")
