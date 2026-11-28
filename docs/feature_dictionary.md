# Feature dictionary (feature version v1)

Table: `features.order_features`, one row per order that has at least one item.
Built by `src/olist_risk/sql/200_build_features.sql`; the contract is `src/olist_risk/features.py`.

**Decision time = the order's purchase timestamp.** Every feature below is known at checkout.

## Keys, metadata and labels (never model inputs)

| Column | Meaning |
|---|---|
| `order_id` | Primary key |
| `purchase_ts` | Purchase timestamp (used for the split and for point-in-time joins) |
| `split` | `train` (< 2018-04-01), `validation` (< 2018-06-01), `test` (later) |
| `label_is_late` | 1 if delivered after the estimated date (calendar dates), 0 if not, NULL if not delivered |
| `label_delay_days` | Delivery date minus estimated date in days (negative = early); analysis only |

## Features

| Column | Meaning | Why it is known at checkout |
|---|---|---|
| `promised_days` | Estimated delivery date minus purchase date | The estimate is shown to the customer at checkout |
| `seller_handoff_days` | Seller's hand-off deadline minus purchase time (days) | The deadline is set when the order is placed |
| `n_items`, `n_sellers` | Items and distinct sellers in the order | The basket is fixed at checkout |
| `items_price_total`, `freight_total`, `freight_ratio` | Item price, freight, and freight share of the total | Prices are shown at checkout |
| `total_weight_g`, `total_volume_cm3` | Summed product weight and volume | Product catalogue data |
| `distance_km` | Seller-to-customer distance between zip-prefix centroids | Both locations are known |
| `same_state` | 1 if seller and customer are in the same state | Both locations are known |
| `purchase_hour`, `purchase_dow`, `purchase_month` | Purchase time parts (dow: 0 = Sunday) | The purchase time itself |
| `n_payments`, `max_installments`, `payment_value_total` | Payment structure | Chosen at checkout |
| `main_payment_type` | Payment type with the largest value | Chosen at checkout |
| `seller_hist_orders` | Orders the seller had delivered before this purchase | Point-in-time history |
| `seller_orders_90d` | Of those, delivered in the 90 days before this purchase | Point-in-time history |
| `seller_late_rate_90d` | Share of those that were late (NULL without history) | Point-in-time history |
| `seller_avg_delay_days_90d` | Average delay in days of those (NULL without history) | Point-in-time history |
| `category` | English category of the first item (Portuguese name if untranslated, `unknown` if missing) | Product catalogue data |
| `seller_state`, `customer_state` | States of the first item's seller and the customer | Both locations are known |

## Deliberately excluded

Approval time, carrier hand-off time, actual delivery time, order status after purchase, and
everything from reviews: all are produced after the decision time and would leak the outcome.

## Known simplifications

- Orders with several sellers use the first item's seller and category (`n_sellers` flags them).
- Orders purchased close to the end of the data may be unlabeled because they were not yet
  delivered when the data was exported; this biases the last weeks of the test period towards
  early deliveries.
