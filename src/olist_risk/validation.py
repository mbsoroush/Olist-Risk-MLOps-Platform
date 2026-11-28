"""Data quality checks on the processed schema.

Each check is a SQL query that returns one number: how many rows violate the rule.
``error`` checks must be zero for the data to be usable; ``warn`` checks document known
quirks of the source data (they never fail the run, but they are always reported).
"""

from __future__ import annotations

from dataclasses import dataclass

from olist_risk.db import SqlRunner
from olist_risk.features import SPLITS
from olist_risk.ingest.specs import RAW_TABLES

ERROR = "error"
WARN = "warn"

# Tables that keep one processed row per raw row.
ONE_TO_ONE_TABLES = (
    "customers",
    "sellers",
    "products",
    "product_category_translation",
    "orders",
    "order_items",
    "order_payments",
    "order_reviews",
)


@dataclass(frozen=True)
class Check:
    name: str
    severity: str
    description: str
    sql: str


@dataclass(frozen=True)
class CheckResult:
    check: Check
    value: int

    @property
    def passed(self) -> bool:
        return self.value == 0


def _raw_tables_empty_sql() -> str:
    terms = " + ".join(f"((SELECT count(*) FROM raw.{spec.name}) = 0)::int" for spec in RAW_TABLES)
    return f"SELECT {terms}"


def _row_count_mismatch_sql() -> str:
    terms = " + ".join(
        f"((SELECT count(*) FROM raw.{table}) <> (SELECT count(*) FROM processed.{table}))::int"
        for table in ONE_TO_ONE_TABLES
    )
    return f"SELECT {terms}"


def _orphans_sql(child: str, child_col: str, parent: str, parent_col: str) -> str:
    return (
        f"SELECT count(*) FROM processed.{child} AS c "
        f"WHERE NOT EXISTS (SELECT 1 FROM processed.{parent} AS p "
        f"WHERE p.{parent_col} = c.{child_col})"
    )


CHECKS: tuple[Check, ...] = (
    Check("raw_tables_empty", ERROR, "Raw tables with zero rows", _raw_tables_empty_sql()),
    Check(
        "row_count_mismatch",
        ERROR,
        "Tables whose processed row count differs from raw",
        _row_count_mismatch_sql(),
    ),
    Check(
        "orders_without_customer",
        ERROR,
        "Orders whose customer_id is not in customers",
        _orphans_sql("orders", "customer_id", "customers", "customer_id"),
    ),
    Check(
        "order_items_without_order",
        ERROR,
        "Order items whose order_id is not in orders",
        _orphans_sql("order_items", "order_id", "orders", "order_id"),
    ),
    Check(
        "order_items_without_product",
        ERROR,
        "Order items whose product_id is not in products",
        _orphans_sql("order_items", "product_id", "products", "product_id"),
    ),
    Check(
        "order_items_without_seller",
        ERROR,
        "Order items whose seller_id is not in sellers",
        _orphans_sql("order_items", "seller_id", "sellers", "seller_id"),
    ),
    Check(
        "order_payments_without_order",
        ERROR,
        "Payments whose order_id is not in orders",
        _orphans_sql("order_payments", "order_id", "orders", "order_id"),
    ),
    Check(
        "order_reviews_without_order",
        ERROR,
        "Reviews whose order_id is not in orders",
        _orphans_sql("order_reviews", "order_id", "orders", "order_id"),
    ),
    Check(
        "orders_missing_purchase_ts",
        ERROR,
        "Orders without a purchase timestamp",
        "SELECT count(*) FROM processed.orders WHERE purchase_ts IS NULL",
    ),
    Check(
        "orders_delivered_without_delivery_ts",
        WARN,
        "Orders with status delivered but no delivery timestamp (no label possible)",
        "SELECT count(*) FROM processed.orders "
        "WHERE order_status = 'delivered' AND delivered_customer_ts IS NULL",
    ),
    Check(
        "orders_delivery_before_purchase",
        WARN,
        "Orders delivered before they were purchased",
        "SELECT count(*) FROM processed.orders WHERE delivered_customer_ts < purchase_ts",
    ),
    Check(
        "orders_without_items",
        WARN,
        "Orders that have no order items (mostly cancelled or unavailable)",
        "SELECT count(*) FROM processed.orders AS o "
        "WHERE NOT EXISTS (SELECT 1 FROM processed.order_items AS i WHERE i.order_id = o.order_id)",
    ),
    Check(
        "order_items_nonpositive_price",
        WARN,
        "Order items with a price of zero or less",
        "SELECT count(*) FROM processed.order_items WHERE price <= 0",
    ),
    Check(
        "customers_zip_not_in_geolocation",
        WARN,
        "Customers whose zip prefix has no geolocation (no distance feature)",
        _orphans_sql("customers", "zip_code_prefix", "geolocation_zip", "zip_code_prefix"),
    ),
    Check(
        "sellers_zip_not_in_geolocation",
        WARN,
        "Sellers whose zip prefix has no geolocation (no distance feature)",
        _orphans_sql("sellers", "zip_code_prefix", "geolocation_zip", "zip_code_prefix"),
    ),
    Check(
        "products_category_not_in_translation",
        WARN,
        "Products whose category has no English translation",
        "SELECT count(*) FROM processed.products AS p WHERE p.category_name IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM processed.product_category_translation AS t "
        "WHERE t.category_name = p.category_name)",
    ),
    Check(
        "order_reviews_duplicate_review_id",
        WARN,
        "review_id values that appear more than once",
        "SELECT count(*) FROM (SELECT review_id FROM processed.order_reviews "
        "GROUP BY review_id HAVING count(*) > 1) AS d",
    ),
)


def _splits_without_labels_sql() -> str:
    values = ", ".join(f"('{split}')" for split in SPLITS)
    return (
        f"SELECT count(*) FROM (VALUES {values}) AS v(split) "
        "WHERE NOT EXISTS (SELECT 1 FROM features.order_features AS f "
        "WHERE f.split = v.split AND f.label_is_late IS NOT NULL)"
    )


# Checks on the feature table. They only run once it exists (see pipeline.validate).
FEATURE_CHECKS: tuple[Check, ...] = (
    Check(
        "features_empty",
        ERROR,
        "Feature table has no rows",
        "SELECT (count(*) = 0)::int FROM features.order_features",
    ),
    Check(
        "features_splits_without_labels",
        ERROR,
        "Splits (train, validation, test) that have no labeled orders",
        _splits_without_labels_sql(),
    ),
    Check(
        "features_missing_orders",
        ERROR,
        "Orders with items and a purchase time that are missing from the feature table",
        "SELECT count(*) FROM processed.orders AS o "
        "WHERE o.purchase_ts IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM processed.order_items AS i WHERE i.order_id = o.order_id) "
        "AND NOT EXISTS (SELECT 1 FROM features.order_features AS f WHERE f.order_id = o.order_id)",
    ),
    Check(
        "features_late_rate_implausible",
        WARN,
        "Overall late rate outside 1%-30% (would point to a label bug)",
        "SELECT (avg(label_is_late::double precision) NOT BETWEEN 0.01 AND 0.30)::int "
        "FROM features.order_features WHERE label_is_late IS NOT NULL",
    ),
    Check(
        "features_negative_promised_days",
        WARN,
        "Orders whose estimated delivery date is before the purchase date",
        "SELECT count(*) FROM features.order_features WHERE promised_days < 0",
    ),
    Check(
        "features_distance_missing",
        WARN,
        "Orders without a seller-to-customer distance",
        "SELECT count(*) FROM features.order_features WHERE distance_km IS NULL",
    ),
    Check(
        "features_seller_cold_start",
        WARN,
        "Orders whose seller had no delivered orders yet (no history)",
        "SELECT count(*) FROM features.order_features WHERE seller_hist_orders = 0",
    ),
)


def run_checks(runner: SqlRunner, checks: tuple[Check, ...] = CHECKS) -> list[CheckResult]:
    results: list[CheckResult] = []
    for check in checks:
        row = runner.fetch_row(check.sql)
        value = int(row[0]) if row and row[0] is not None else 0
        results.append(CheckResult(check, value))
    return results


def has_errors(results: list[CheckResult]) -> bool:
    return any(not result.passed and result.check.severity == ERROR for result in results)


def _status(result: CheckResult) -> str:
    if result.passed:
        return "PASS"
    return "FAIL" if result.check.severity == ERROR else "WARN"


def format_report(results: list[CheckResult]) -> str:
    lines = []
    for result in results:
        check = result.check
        status = _status(result)
        lines.append(f"[{status}] {check.name:<40} {result.value:>9}  {check.description}")
    failed = sum(1 for r in results if not r.passed and r.check.severity == ERROR)
    warned = sum(1 for r in results if not r.passed and r.check.severity == WARN)
    lines.append("")
    lines.append(f"{len(results)} checks: {failed} failed, {warned} with warnings")
    return "\n".join(lines)
