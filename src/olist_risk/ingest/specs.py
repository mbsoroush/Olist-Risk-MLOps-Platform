"""What the raw Olist files look like. The single source of truth for raw tables."""

from __future__ import annotations

from dataclasses import dataclass

from olist_risk.constants import RAW_SCHEMA


@dataclass(frozen=True)
class TableSpec:
    name: str
    filename: str
    columns: tuple[str, ...]


RAW_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="customers",
        filename="olist_customers_dataset.csv",
        columns=(
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
    ),
    TableSpec(
        name="geolocation",
        filename="olist_geolocation_dataset.csv",
        columns=(
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ),
    ),
    TableSpec(
        name="order_items",
        filename="olist_order_items_dataset.csv",
        columns=(
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ),
    ),
    TableSpec(
        name="order_payments",
        filename="olist_order_payments_dataset.csv",
        columns=(
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
    ),
    TableSpec(
        name="order_reviews",
        filename="olist_order_reviews_dataset.csv",
        columns=(
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ),
    ),
    TableSpec(
        name="orders",
        filename="olist_orders_dataset.csv",
        columns=(
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
    ),
    TableSpec(
        name="products",
        filename="olist_products_dataset.csv",
        columns=(
            "product_id",
            "product_category_name",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
    ),
    TableSpec(
        name="sellers",
        filename="olist_sellers_dataset.csv",
        columns=(
            "seller_id",
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state",
        ),
    ),
    TableSpec(
        name="product_category_translation",
        filename="product_category_name_translation.csv",
        columns=(
            "product_category_name",
            "product_category_name_english",
        ),
    ),
)


def get_spec(name: str) -> TableSpec:
    for spec in RAW_TABLES:
        if spec.name == name:
            return spec
    known = ", ".join(spec.name for spec in RAW_TABLES)
    raise KeyError(f"unknown raw table {name!r} (known: {known})")


def raw_drop_sql(spec: TableSpec) -> str:
    return f"DROP TABLE IF EXISTS {RAW_SCHEMA}.{spec.name}"


def raw_create_sql(spec: TableSpec) -> str:
    """Raw tables mirror the file exactly: every column is text, no constraints."""
    columns = ",\n".join(f"    {column} text" for column in spec.columns)
    return f"CREATE TABLE {RAW_SCHEMA}.{spec.name} (\n{columns}\n)"


def raw_copy_sql(spec: TableSpec) -> str:
    columns = ", ".join(spec.columns)
    return (
        f"COPY {RAW_SCHEMA}.{spec.name} ({columns}) "
        "FROM STDIN WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')"
    )
