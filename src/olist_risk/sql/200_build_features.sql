-- Build the feature table: one row per order that has at least one item.
-- Decision time is the purchase timestamp: only checkout-time information is used.
-- Outcome columns (delivery timestamps) may appear ONLY inside the blocks fenced by the
-- begin/end outcome marker comments: the label, and the seller history that is joined
-- point-in-time. A test enforces this. Features that describe the past use only orders delivered strictly
-- before the current order's purchase time.
-- Feature version: v1. Split boundaries must match SPLIT_BOUNDARIES in features.py.

CREATE SCHEMA IF NOT EXISTS features;

CREATE TABLE IF NOT EXISTS features.build_log (
    id              bigserial PRIMARY KEY,
    feature_version text        NOT NULL,
    n_rows          bigint      NOT NULL,
    n_labeled       bigint      NOT NULL,
    n_late          bigint      NOT NULL,
    built_at        timestamptz NOT NULL DEFAULT now()
);

DROP TABLE IF EXISTS features.order_features;
DROP TABLE IF EXISTS features.seller_order_history;

-- OUTCOME-BEGIN
-- One row per (seller, order) that was delivered: when, and how many days after the estimate.
CREATE TABLE features.seller_order_history AS
SELECT
    i.seller_id,
    o.order_id,
    o.delivered_customer_ts AS delivered_ts,
    o.delivered_customer_ts::date - o.estimated_delivery_ts::date AS delay_days
FROM processed.orders AS o
JOIN (SELECT DISTINCT order_id, seller_id FROM processed.order_items) AS i
    ON i.order_id = o.order_id
WHERE o.order_status = 'delivered'
  AND o.delivered_customer_ts IS NOT NULL
  AND o.estimated_delivery_ts IS NOT NULL;
-- OUTCOME-END

CREATE INDEX idx_seller_order_history
    ON features.seller_order_history (seller_id, delivered_ts);
ANALYZE features.seller_order_history;

CREATE TABLE features.order_features AS
WITH
item_totals AS (
    SELECT
        i.order_id,
        count(*)::integer AS n_items,
        count(DISTINCT i.seller_id)::integer AS n_sellers,
        sum(i.price)::double precision AS items_price_total,
        sum(i.freight_value)::double precision AS freight_total,
        sum(p.weight_g)::double precision AS total_weight_g,
        sum(p.length_cm::double precision * p.height_cm * p.width_cm) AS total_volume_cm3,
        min(i.shipping_limit_ts) AS first_shipping_limit_ts
    FROM processed.order_items AS i
    LEFT JOIN processed.products AS p ON p.product_id = i.product_id
    GROUP BY i.order_id
),
first_item AS (
    -- The "primary" seller and category of an order are those of its first item.
    SELECT DISTINCT ON (i.order_id)
        i.order_id,
        i.seller_id,
        p.category_name
    FROM processed.order_items AS i
    LEFT JOIN processed.products AS p ON p.product_id = i.product_id
    ORDER BY i.order_id, i.order_item_id
),
payment_totals AS (
    SELECT
        order_id,
        count(*)::integer AS n_payments,
        max(payment_installments) AS max_installments,
        sum(payment_value)::double precision AS payment_value_total
    FROM processed.order_payments
    GROUP BY order_id
),
main_payment AS (
    SELECT DISTINCT ON (order_id)
        order_id,
        payment_type AS main_payment_type
    FROM processed.order_payments
    ORDER BY order_id, payment_value DESC NULLS LAST, payment_sequential
),
-- OUTCOME-BEGIN
outcomes AS (
    SELECT
        o.order_id,
        CASE WHEN o.order_status = 'delivered' AND o.delivered_customer_ts IS NOT NULL
             THEN (o.delivered_customer_ts::date > o.estimated_delivery_ts::date)::int::smallint
        END AS label_is_late,
        CASE WHEN o.order_status = 'delivered' AND o.delivered_customer_ts IS NOT NULL
             THEN o.delivered_customer_ts::date - o.estimated_delivery_ts::date
        END AS label_delay_days
    FROM processed.orders AS o
),
-- OUTCOME-END
base AS (
    SELECT
        o.order_id,
        o.purchase_ts,
        o.estimated_delivery_ts,
        c.state AS customer_state,
        cg.lat AS customer_lat,
        cg.lng AS customer_lng,
        f.seller_id,
        f.category_name,
        s.state AS seller_state,
        sg.lat AS seller_lat,
        sg.lng AS seller_lng
    FROM processed.orders AS o
    JOIN processed.customers AS c ON c.customer_id = o.customer_id
    JOIN first_item AS f ON f.order_id = o.order_id
    LEFT JOIN processed.sellers AS s ON s.seller_id = f.seller_id
    LEFT JOIN processed.geolocation_zip AS cg ON cg.zip_code_prefix = c.zip_code_prefix
    LEFT JOIN processed.geolocation_zip AS sg ON sg.zip_code_prefix = s.zip_code_prefix
    WHERE o.purchase_ts IS NOT NULL
)
SELECT
    b.order_id,
    b.purchase_ts,
    CASE WHEN b.purchase_ts < timestamp '2018-04-01' THEN 'train'
         WHEN b.purchase_ts < timestamp '2018-06-01' THEN 'validation'
         ELSE 'test'
    END AS split,
    oc.label_is_late,
    oc.label_delay_days,
    -- Promise and logistics: known at checkout.
    b.estimated_delivery_ts::date - b.purchase_ts::date AS promised_days,
    (extract(epoch FROM (it.first_shipping_limit_ts - b.purchase_ts)) / 86400.0)::double precision
        AS seller_handoff_days,
    it.n_items,
    it.n_sellers,
    it.items_price_total,
    it.freight_total,
    it.freight_total / nullif(it.freight_total + it.items_price_total, 0) AS freight_ratio,
    it.total_weight_g,
    it.total_volume_cm3,
    -- Great-circle distance (km) between the seller's and the customer's zip-prefix centroids.
    CASE WHEN b.seller_lat IS NOT NULL AND b.customer_lat IS NOT NULL THEN
        2 * 6371.0 * asin(sqrt(least(1.0,
            power(sin(radians(b.customer_lat - b.seller_lat) / 2), 2)
            + cos(radians(b.seller_lat)) * cos(radians(b.customer_lat))
              * power(sin(radians(b.customer_lng - b.seller_lng) / 2), 2)
        )))
    END AS distance_km,
    (b.seller_state = b.customer_state)::int::smallint AS same_state,
    extract(hour FROM b.purchase_ts)::integer AS purchase_hour,
    extract(dow FROM b.purchase_ts)::integer AS purchase_dow,
    extract(month FROM b.purchase_ts)::integer AS purchase_month,
    coalesce(pt.n_payments, 0) AS n_payments,
    pt.max_installments,
    pt.payment_value_total,
    -- Seller track record, strictly from orders delivered before this order's purchase.
    sh.seller_hist_orders,
    sh.seller_orders_90d,
    sh.seller_late_rate_90d,
    sh.seller_avg_delay_days_90d,
    coalesce(t.category_name_english, b.category_name, 'unknown') AS category,
    b.seller_state,
    b.customer_state,
    mp.main_payment_type
FROM base AS b
JOIN item_totals AS it ON it.order_id = b.order_id
JOIN outcomes AS oc ON oc.order_id = b.order_id
LEFT JOIN payment_totals AS pt ON pt.order_id = b.order_id
LEFT JOIN main_payment AS mp ON mp.order_id = b.order_id
LEFT JOIN processed.product_category_translation AS t ON t.category_name = b.category_name
LEFT JOIN LATERAL (
    SELECT
        count(*)::integer AS seller_hist_orders,
        (count(*) FILTER (WHERE h.delivered_ts >= b.purchase_ts - interval '90 days'))::integer
            AS seller_orders_90d,
        (avg((h.delay_days > 0)::int)
            FILTER (WHERE h.delivered_ts >= b.purchase_ts - interval '90 days'))::double precision
            AS seller_late_rate_90d,
        (avg(h.delay_days)
            FILTER (WHERE h.delivered_ts >= b.purchase_ts - interval '90 days'))::double precision
            AS seller_avg_delay_days_90d
    FROM features.seller_order_history AS h
    WHERE h.seller_id = b.seller_id
      AND h.order_id <> b.order_id
      AND h.delivered_ts < b.purchase_ts
) AS sh ON true;

ALTER TABLE features.order_features ADD PRIMARY KEY (order_id);
CREATE INDEX idx_order_features_split ON features.order_features (split);
ANALYZE features.order_features;

INSERT INTO features.build_log (feature_version, n_rows, n_labeled, n_late)
SELECT
    'v1',
    count(*),
    count(label_is_late),
    coalesce(sum(label_is_late), 0)
FROM features.order_features;
