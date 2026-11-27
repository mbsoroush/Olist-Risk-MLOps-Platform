"""End-to-end tests of the data layer against a real PostgreSQL (the olist_test database)."""

from decimal import Decimal

import pytest

from olist_risk.ingest.loader import IngestError, load_raw
from olist_risk.ingest.specs import RAW_TABLES
from olist_risk.pipeline import build_processed, init_database, processed_row_counts, validate
from olist_risk.validation import has_errors

pytestmark = pytest.mark.integration


def _scalar(conn, sql, params=None):
    return conn.execute(sql, params).fetchone()[0]


def _loaded(conn, runner, olist_dir):
    init_database(runner)
    load_raw(conn, olist_dir)
    build_processed(runner)


def test_ingest_loads_every_table_as_text(conn, runner, olist_dir, expected_raw_counts):
    init_database(runner)
    counts = load_raw(conn, olist_dir)
    assert counts == expected_raw_counts
    not_text = conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'raw' AND table_name <> 'load_log' AND data_type <> 'text'"
    ).fetchall()
    assert not_text == []
    assert _scalar(conn, "SELECT count(*) FROM raw.load_log") == len(RAW_TABLES)
    digests = conn.execute("SELECT file_sha256 FROM raw.load_log").fetchall()
    assert all(len(row[0]) == 64 for row in digests)


def test_ingest_keeps_quoted_text_exactly(conn, runner, olist_dir):
    init_database(runner)
    load_raw(conn, olist_dir)
    message = _scalar(
        conn, "SELECT review_comment_message FROM raw.order_reviews WHERE order_id = 'o2'"
    )
    assert message == "Chegou tarde,\nnão gostei"
    empty = _scalar(conn, "SELECT product_category_name FROM raw.products WHERE product_id = 'p2'")
    assert empty == ""


def test_ingest_is_repeatable(conn, runner, olist_dir, expected_raw_counts):
    init_database(runner)
    load_raw(conn, olist_dir)
    counts = load_raw(conn, olist_dir)
    assert counts == expected_raw_counts
    assert _scalar(conn, "SELECT count(*) FROM raw.orders") == expected_raw_counts["orders"]
    assert _scalar(conn, "SELECT count(*) FROM raw.load_log") == 2 * len(RAW_TABLES)


def test_ingest_can_load_selected_tables(conn, runner, olist_dir):
    init_database(runner)
    counts = load_raw(conn, olist_dir, ["orders", "customers"])
    assert set(counts) == {"orders", "customers"}


def test_ingest_rejects_a_file_with_a_wrong_header(conn, runner, olist_dir):
    init_database(runner)
    orders = olist_dir / "olist_orders_dataset.csv"
    text = orders.read_text(encoding="utf-8").replace("order_status", "status")
    orders.write_text(text, encoding="utf-8")
    with pytest.raises(IngestError, match="unexpected header"):
        load_raw(conn, olist_dir)


def test_processed_build_cleans_and_types_the_data(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)

    zips = dict(conn.execute("SELECT customer_id, zip_code_prefix FROM processed.customers"))
    assert zips == {"c1": "01046", "c2": "14409", "c3": "99999"}

    n_points, lat = conn.execute(
        "SELECT n_points, lat FROM processed.geolocation_zip WHERE zip_code_prefix = '01046'"
    ).fetchone()
    assert n_points == 2
    assert lat == pytest.approx(-23.56)

    types = dict(
        conn.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'processed' AND table_name = 'orders'"
        )
    )
    assert types["purchase_ts"] == "timestamp without time zone"

    price = _scalar(
        conn,
        "SELECT price FROM processed.order_items WHERE order_id = 'o1' AND order_item_id = 1",
    )
    assert price == Decimal("58.90")

    assert conn.execute(
        "SELECT category_name, weight_g FROM processed.products WHERE product_id = 'p2'"
    ).fetchone() == (None, None)
    assert (
        _scalar(conn, "SELECT delivered_customer_ts FROM processed.orders WHERE order_id = 'o3'")
        is None
    )
    message = _scalar(
        conn, "SELECT comment_message FROM processed.order_reviews WHERE order_id = 'o2'"
    )
    assert message == "Chegou tarde,\nnão gostei"


def test_processed_build_is_repeatable(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    first = processed_row_counts(runner)
    build_processed(runner)
    assert processed_row_counts(runner) == first
    assert first["orders"] == 4
    assert first["geolocation_zip"] == 3


def test_validation_passes_on_the_clean_fixture_and_reports_known_quirks(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    results = {result.check.name: result.value for result in validate(runner)}
    assert not has_errors(validate(runner))
    assert results["orders_delivered_without_delivery_ts"] == 1
    assert results["orders_without_items"] == 1
    assert results["products_category_not_in_translation"] == 1
    assert results["order_reviews_duplicate_review_id"] == 1
    assert results["customers_zip_not_in_geolocation"] == 1
    assert results["sellers_zip_not_in_geolocation"] == 0


def test_validation_flags_broken_data(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    conn.execute(
        "INSERT INTO processed.order_items (order_id, order_item_id, product_id, seller_id) "
        "VALUES ('ghost', 1, 'p1', 's1')"
    )
    results = {result.check.name: result.value for result in validate(runner)}
    assert has_errors(validate(runner))
    assert results["order_items_without_order"] == 1
    assert results["row_count_mismatch"] == 1
