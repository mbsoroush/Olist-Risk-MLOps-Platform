"""Integration tests for the feature table, including point-in-time (leakage) guarantees."""

import pytest

from olist_risk.features import ALL_COLUMNS, FEATURE_COLUMNS, SPLITS
from olist_risk.ingest.loader import load_raw
from olist_risk.pipeline import (
    build_features,
    build_processed,
    feature_summary,
    init_database,
    validate,
)

pytestmark = pytest.mark.integration


def _loaded(conn, runner, olist_dir):
    init_database(runner)
    load_raw(conn, olist_dir)
    build_processed(runner)
    build_features(runner)


def _row(conn, order_id):
    cursor = conn.execute("SELECT * FROM features.order_features WHERE order_id = %s", (order_id,))
    names = [column.name for column in cursor.description]
    return dict(zip(names, cursor.fetchone(), strict=True))


def _features_of(conn, order_id):
    row = _row(conn, order_id)
    return {column: row[column] for column in FEATURE_COLUMNS}


def test_feature_table_has_exactly_the_declared_columns(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    columns = {
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'features' AND table_name = 'order_features'"
        )
    }
    assert columns == set(ALL_COLUMNS)


def test_one_row_per_order_that_has_items(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    ids = {row[0] for row in conn.execute("SELECT order_id FROM features.order_features")}
    assert ids == {"o1", "o2", "o4"}


def test_features_and_labels_for_the_standard_fixture(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)

    o1 = _row(conn, "o1")
    assert o1["split"] == "train"
    assert o1["label_is_late"] == 0
    assert o1["label_delay_days"] == -5
    assert o1["promised_days"] == 14
    assert o1["seller_handoff_days"] == pytest.approx(4.0)
    assert o1["n_items"] == 2
    assert o1["n_sellers"] == 1
    assert o1["items_price_total"] == pytest.approx(117.8)
    assert o1["freight_total"] == pytest.approx(26.58)
    assert o1["freight_ratio"] == pytest.approx(26.58 / 144.38)
    assert o1["total_weight_g"] == pytest.approx(450)
    assert o1["total_volume_cm3"] == pytest.approx(4480)
    assert 60 < o1["distance_km"] < 110
    assert o1["same_state"] == 1
    assert (o1["purchase_hour"], o1["purchase_dow"], o1["purchase_month"]) == (10, 1, 1)
    assert o1["n_payments"] == 2
    assert o1["max_installments"] == 2
    assert o1["payment_value_total"] == pytest.approx(118.88)
    assert o1["main_payment_type"] == "credit_card"
    assert o1["category"] == "perfumery"
    assert o1["seller_hist_orders"] == 0
    assert o1["seller_late_rate_90d"] is None

    o2 = _row(conn, "o2")
    assert (o2["label_is_late"], o2["label_delay_days"]) == (1, 10)
    assert o2["category"] == "unknown"
    assert 250 < o2["distance_km"] < 450

    o4 = _row(conn, "o4")
    assert o4["split"] == "validation"
    assert o4["label_is_late"] is None
    assert o4["category"] == "categoria_desconhecida"
    assert o4["seller_hist_orders"] == 1
    assert o4["seller_orders_90d"] == 1
    assert o4["seller_late_rate_90d"] == pytest.approx(0.0)
    assert o4["seller_avg_delay_days_90d"] == pytest.approx(-5.0)


def test_build_is_repeatable_and_logged(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    build_features(runner)
    assert conn.execute("SELECT count(*) FROM features.order_features").fetchone()[0] == 3
    logged = conn.execute(
        "SELECT feature_version, n_rows, n_labeled, n_late FROM features.build_log ORDER BY id"
    ).fetchall()
    assert logged == [("v1", 3, 2, 1), ("v1", 3, 2, 1)]


def test_feature_summary_and_checks_on_the_fixture(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    summary = {item.split: item for item in feature_summary(runner)}
    assert list(summary) == list(SPLITS)
    assert (summary["train"].rows, summary["train"].labeled) == (2, 2)
    assert summary["train"].late_rate == pytest.approx(0.5)
    assert (summary["validation"].rows, summary["validation"].labeled) == (1, 0)
    assert summary["test"].rows == 0

    results = {result.check.name: result.value for result in validate(runner)}
    assert results["features_empty"] == 0
    assert results["features_missing_orders"] == 0
    assert results["features_splits_without_labels"] == 2
    assert results["features_seller_cold_start"] == 2


def _add_timeline(conn):
    """A seller 'sx' with a known delivery history around the target order 'x'."""
    conn.execute(
        "INSERT INTO processed.sellers (seller_id, zip_code_prefix, city, state) "
        "VALUES ('sx', '13023', 'campinas', 'SP')"
    )
    orders = [
        ("h0", "2017-09-01 10:00:00", "2017-09-10 12:00:00", "2017-09-20 00:00:00"),
        ("h1", "2018-01-01 10:00:00", "2018-01-10 12:00:00", "2018-01-15 00:00:00"),
        ("h2", "2018-01-02 10:00:00", "2018-02-20 12:00:00", "2018-01-20 00:00:00"),
        ("sd", "2018-01-05 10:00:00", "2018-01-15 18:00:00", "2018-01-15 00:00:00"),
        ("x", "2018-02-01 10:00:00", "2018-02-12 12:00:00", "2018-02-15 00:00:00"),
    ]
    for order_id, purchase, delivered, estimated in orders:
        conn.execute(
            "INSERT INTO processed.orders (order_id, customer_id, order_status, purchase_ts, "
            "delivered_customer_ts, estimated_delivery_ts) "
            "VALUES (%s, 'c1', 'delivered', %s, %s, %s)",
            (order_id, purchase, delivered, estimated),
        )
        conn.execute(
            "INSERT INTO processed.order_items (order_id, order_item_id, product_id, seller_id, "
            "shipping_limit_ts, price, freight_value) VALUES (%s, 1, 'p1', 'sx', %s, 10, 1)",
            (order_id, purchase),
        )


def _set_delivered(conn, order_id, delivered):
    conn.execute(
        "UPDATE processed.orders SET delivered_customer_ts = %s WHERE order_id = %s",
        (delivered, order_id),
    )


def test_label_uses_calendar_dates_not_timestamps(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    _add_timeline(conn)
    build_features(runner)
    same_day = _row(conn, "sd")
    assert same_day["label_is_late"] == 0
    assert same_day["label_delay_days"] == 0
    late = _row(conn, "h2")
    assert (late["label_is_late"], late["label_delay_days"]) == (1, 31)


def test_seller_history_uses_only_orders_delivered_before_purchase(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    _add_timeline(conn)
    build_features(runner)
    x = _row(conn, "x")
    assert x["seller_hist_orders"] == 3
    assert x["seller_orders_90d"] == 2
    assert x["seller_late_rate_90d"] == pytest.approx(0.0)
    assert x["seller_avg_delay_days_90d"] == pytest.approx(-2.5)


def test_features_do_not_change_when_future_outcomes_change(conn, runner, olist_dir):
    _loaded(conn, runner, olist_dir)
    _add_timeline(conn)
    build_features(runner)
    before = _features_of(conn, "x")

    _set_delivered(conn, "h2", "2018-03-05 12:00:00")
    _set_delivered(conn, "x", "2018-02-28 12:00:00")
    build_features(runner)

    assert _features_of(conn, "x") == before
    assert _row(conn, "x")["label_delay_days"] == 13


def test_features_do_change_when_a_past_outcome_changes(conn, runner, olist_dir):
    """The control for the test above: history that was delivered before purchase counts."""
    _loaded(conn, runner, olist_dir)
    _add_timeline(conn)
    _set_delivered(conn, "h2", "2018-01-25 12:00:00")
    build_features(runner)
    x = _row(conn, "x")
    assert x["seller_hist_orders"] == 4
    assert x["seller_orders_90d"] == 3
    assert x["seller_late_rate_90d"] == pytest.approx(1 / 3)
    assert x["seller_avg_delay_days_90d"] == pytest.approx(0.0)
