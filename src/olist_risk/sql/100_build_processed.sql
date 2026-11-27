-- Rebuild the processed schema from the raw schema.
-- Raw stays untouched; processed is always derived and can be rebuilt at any time.
-- Cleaning rules:
--   * text columns are trimmed; empty strings become NULL
--   * zip prefixes are left-padded to 5 digits (the source files lose leading zeros)
--   * timestamps and numbers are cast to real types (a bad value fails the build loudly)
--   * geolocation (1M rows, many per zip prefix) is reduced to one centroid per prefix,
--     using the median of points that fall inside Brazil's bounding box
-- Primary keys are enforced here; referential problems are reported by `validate`.

DROP SCHEMA IF EXISTS processed CASCADE;
CREATE SCHEMA processed;

-- customers ------------------------------------------------------------------------------
CREATE TABLE processed.customers (
    customer_id        text PRIMARY KEY,
    customer_unique_id text NOT NULL,
    zip_code_prefix    text NOT NULL,
    city               text,
    state              text
);

INSERT INTO processed.customers (customer_id, customer_unique_id, zip_code_prefix, city, state)
SELECT
    trim(customer_id),
    trim(customer_unique_id),
    lpad(nullif(trim(customer_zip_code_prefix), ''), 5, '0'),
    lower(nullif(trim(customer_city), '')),
    upper(nullif(trim(customer_state), ''))
FROM raw.customers;

-- sellers --------------------------------------------------------------------------------
CREATE TABLE processed.sellers (
    seller_id       text PRIMARY KEY,
    zip_code_prefix text NOT NULL,
    city            text,
    state           text
);

INSERT INTO processed.sellers (seller_id, zip_code_prefix, city, state)
SELECT
    trim(seller_id),
    lpad(nullif(trim(seller_zip_code_prefix), ''), 5, '0'),
    lower(nullif(trim(seller_city), '')),
    upper(nullif(trim(seller_state), ''))
FROM raw.sellers;

-- geolocation: one centroid per zip prefix -----------------------------------------------
CREATE TABLE processed.geolocation_zip (
    zip_code_prefix text PRIMARY KEY,
    lat             double precision NOT NULL,
    lng             double precision NOT NULL,
    n_points        integer NOT NULL
);

INSERT INTO processed.geolocation_zip (zip_code_prefix, lat, lng, n_points)
SELECT
    zip_code_prefix,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY lat),
    percentile_cont(0.5) WITHIN GROUP (ORDER BY lng),
    count(*)::integer
FROM (
    SELECT
        lpad(nullif(trim(geolocation_zip_code_prefix), ''), 5, '0') AS zip_code_prefix,
        nullif(trim(geolocation_lat), '')::double precision AS lat,
        nullif(trim(geolocation_lng), '')::double precision AS lng
    FROM raw.geolocation
) AS points
WHERE zip_code_prefix IS NOT NULL
  AND lat BETWEEN -34 AND 6
  AND lng BETWEEN -75 AND -33
GROUP BY zip_code_prefix;

-- products (fixes the misspelled "lenght" columns) ---------------------------------------
CREATE TABLE processed.products (
    product_id         text PRIMARY KEY,
    category_name      text,
    name_length        integer,
    description_length integer,
    photos_qty         integer,
    weight_g           integer,
    length_cm          integer,
    height_cm          integer,
    width_cm           integer
);

INSERT INTO processed.products (
    product_id, category_name, name_length, description_length, photos_qty,
    weight_g, length_cm, height_cm, width_cm
)
SELECT
    trim(product_id),
    nullif(trim(product_category_name), ''),
    nullif(trim(product_name_lenght), '')::numeric::integer,
    nullif(trim(product_description_lenght), '')::numeric::integer,
    nullif(trim(product_photos_qty), '')::numeric::integer,
    nullif(trim(product_weight_g), '')::numeric::integer,
    nullif(trim(product_length_cm), '')::numeric::integer,
    nullif(trim(product_height_cm), '')::numeric::integer,
    nullif(trim(product_width_cm), '')::numeric::integer
FROM raw.products;

-- product category translation -----------------------------------------------------------
CREATE TABLE processed.product_category_translation (
    category_name         text PRIMARY KEY,
    category_name_english text NOT NULL
);

INSERT INTO processed.product_category_translation (category_name, category_name_english)
SELECT
    trim(product_category_name),
    trim(product_category_name_english)
FROM raw.product_category_translation;

-- orders ---------------------------------------------------------------------------------
CREATE TABLE processed.orders (
    order_id              text PRIMARY KEY,
    customer_id           text NOT NULL,
    order_status          text NOT NULL,
    purchase_ts           timestamp,
    approved_ts           timestamp,
    delivered_carrier_ts  timestamp,
    delivered_customer_ts timestamp,
    estimated_delivery_ts timestamp
);

INSERT INTO processed.orders (
    order_id, customer_id, order_status, purchase_ts, approved_ts,
    delivered_carrier_ts, delivered_customer_ts, estimated_delivery_ts
)
SELECT
    trim(order_id),
    trim(customer_id),
    lower(trim(order_status)),
    nullif(trim(order_purchase_timestamp), '')::timestamp,
    nullif(trim(order_approved_at), '')::timestamp,
    nullif(trim(order_delivered_carrier_date), '')::timestamp,
    nullif(trim(order_delivered_customer_date), '')::timestamp,
    nullif(trim(order_estimated_delivery_date), '')::timestamp
FROM raw.orders;

-- order items ----------------------------------------------------------------------------
CREATE TABLE processed.order_items (
    order_id          text    NOT NULL,
    order_item_id     integer NOT NULL,
    product_id        text    NOT NULL,
    seller_id         text    NOT NULL,
    shipping_limit_ts timestamp,
    price             numeric(12, 2),
    freight_value     numeric(12, 2),
    PRIMARY KEY (order_id, order_item_id)
);

INSERT INTO processed.order_items (
    order_id, order_item_id, product_id, seller_id, shipping_limit_ts, price, freight_value
)
SELECT
    trim(order_id),
    trim(order_item_id)::integer,
    trim(product_id),
    trim(seller_id),
    nullif(trim(shipping_limit_date), '')::timestamp,
    nullif(trim(price), '')::numeric(12, 2),
    nullif(trim(freight_value), '')::numeric(12, 2)
FROM raw.order_items;

-- order payments -------------------------------------------------------------------------
CREATE TABLE processed.order_payments (
    order_id             text    NOT NULL,
    payment_sequential   integer NOT NULL,
    payment_type         text,
    payment_installments integer,
    payment_value        numeric(12, 2),
    PRIMARY KEY (order_id, payment_sequential)
);

INSERT INTO processed.order_payments (
    order_id, payment_sequential, payment_type, payment_installments, payment_value
)
SELECT
    trim(order_id),
    trim(payment_sequential)::integer,
    lower(nullif(trim(payment_type), '')),
    nullif(trim(payment_installments), '')::integer,
    nullif(trim(payment_value), '')::numeric(12, 2)
FROM raw.order_payments;

-- order reviews (written AFTER delivery: never a feature for predicting delay) -----------
-- review_id is not unique in the source data, so this table has no primary key.
CREATE TABLE processed.order_reviews (
    review_id       text NOT NULL,
    order_id        text NOT NULL,
    review_score    smallint,
    comment_title   text,
    comment_message text,
    created_ts      timestamp,
    answered_ts     timestamp
);

INSERT INTO processed.order_reviews (
    review_id, order_id, review_score, comment_title, comment_message, created_ts, answered_ts
)
SELECT
    trim(review_id),
    trim(order_id),
    nullif(trim(review_score), '')::smallint,
    nullif(trim(review_comment_title), ''),
    nullif(trim(review_comment_message), ''),
    nullif(trim(review_creation_date), '')::timestamp,
    nullif(trim(review_answer_timestamp), '')::timestamp
FROM raw.order_reviews;

-- indexes for the joins used by the feature queries --------------------------------------
CREATE INDEX idx_orders_customer ON processed.orders (customer_id);
CREATE INDEX idx_order_items_product ON processed.order_items (product_id);
CREATE INDEX idx_order_items_seller ON processed.order_items (seller_id);
CREATE INDEX idx_order_reviews_order ON processed.order_reviews (order_id);

ANALYZE processed.customers;
ANALYZE processed.sellers;
ANALYZE processed.geolocation_zip;
ANALYZE processed.products;
ANALYZE processed.product_category_translation;
ANALYZE processed.orders;
ANALYZE processed.order_items;
ANALYZE processed.order_payments;
ANALYZE processed.order_reviews;
