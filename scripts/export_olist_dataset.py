#!/usr/bin/env python3
"""Export a leak-free Olist late-delivery dataset (one row per delivered order).

Target: is_late = order_delivered_customer_date > order_estimated_delivery_date.
Features use only information known at order approval (before shipment).
Excluded on purpose: order_delivered_carrier_date, order_delivered_customer_date,
order_status, all review columns, IDs.
Reads the read-only DSN HARNESS_READER_DSN_LOCAL from /workspace/analytics-harness/.env
(value never printed).
"""
import os, pathlib, psycopg2, pandas as pd

SPLIT_DATE = "2018-06-01"  # train: purchase < SPLIT_DATE, test: purchase >= SPLIT_DATE
OUT = pathlib.Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)

SQL = """
WITH items AS (
  SELECT oi.order_id,
         count(*) AS n_items,
         count(DISTINCT oi.product_id) AS n_products,
         count(DISTINCT oi.seller_id) AS n_sellers,
         sum(oi.price) AS total_price,
         sum(oi.freight_value) AS total_freight,
         max(oi.shipping_limit_date) AS shipping_limit_date,
         sum(p.product_weight_g) AS total_weight_g,
         sum(p.product_length_cm * p.product_height_cm * p.product_width_cm) AS total_volume_cm3,
         max(p.product_weight_g) AS max_item_weight_g,
         avg(p.product_photos_qty) AS avg_photos_qty
  FROM olist.order_items oi LEFT JOIN olist.products p USING (product_id)
  GROUP BY oi.order_id),
first_item AS (
  SELECT DISTINCT ON (oi.order_id) oi.order_id, oi.seller_id,
         coalesce(t.product_category_name_english, p.product_category_name) AS product_category
  FROM olist.order_items oi
  LEFT JOIN olist.products p USING (product_id)
  LEFT JOIN olist.product_category_name_translation t USING (product_category_name)
  ORDER BY oi.order_id, oi.price DESC, oi.order_item_id),
pay AS (
  SELECT order_id,
         (array_agg(payment_type ORDER BY payment_value DESC))[1] AS payment_type,
         max(payment_installments) AS payment_installments,
         count(*) AS n_payments
  FROM olist.order_payments GROUP BY order_id)
SELECT o.order_id, o.order_purchase_timestamp, o.order_approved_at,
       o.order_estimated_delivery_date,
       i.n_items, i.n_products, i.n_sellers, i.total_price, i.total_freight,
       i.total_weight_g, i.total_volume_cm3, i.max_item_weight_g, i.avg_photos_qty,
       i.shipping_limit_date,
       f.product_category,
       c.customer_state, c.customer_zip_code_prefix,
       s.seller_state, s.seller_zip_code_prefix,
       pay.payment_type, pay.payment_installments, pay.n_payments,
       (o.order_delivered_customer_date > o.order_estimated_delivery_date)::int AS is_late
FROM olist.orders o
JOIN items i USING (order_id)
JOIN first_item f USING (order_id)
JOIN olist.customers c USING (customer_id)
JOIN olist.sellers s ON s.seller_id = f.seller_id
LEFT JOIN pay USING (order_id)
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_approved_at IS NOT NULL
"""

def dsn():
    for line in open("/workspace/analytics-harness/.env"):
        if line.startswith("HARNESS_READER_DSN_LOCAL="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("HARNESS_READER_DSN_LOCAL not found")

with psycopg2.connect(dsn()) as conn:
    df = pd.read_sql(SQL, conn)

for col in ["order_purchase_timestamp", "order_approved_at", "order_estimated_delivery_date", "shipping_limit_date"]:
    df[col] = pd.to_datetime(df[col])
for col in ["total_price", "total_freight", "avg_photos_qty"]:
    df[col] = df[col].astype(float)

pt = df.order_purchase_timestamp
out = pd.DataFrame({
    "order_id": df.order_id,
    "purchase_ts": pt,
    "purchase_month": pt.dt.month,
    "purchase_dow": pt.dt.dayofweek,
    "purchase_hour": pt.dt.hour,
    "approval_delay_hours": (df.order_approved_at - pt).dt.total_seconds() / 3600,
    "estimated_lead_days": (df.order_estimated_delivery_date - pt).dt.total_seconds() / 86400,
    "shipping_limit_days": (df.shipping_limit_date - df.order_approved_at).dt.total_seconds() / 86400,
    "n_items": df.n_items, "n_products": df.n_products, "n_sellers": df.n_sellers,
    "total_price": df.total_price, "total_freight": df.total_freight,
    "freight_to_price": df.total_freight / df.total_price.where(df.total_price > 0),
    "total_weight_g": df.total_weight_g, "total_volume_cm3": df.total_volume_cm3,
    "max_item_weight_g": df.max_item_weight_g, "avg_photos_qty": df.avg_photos_qty,
    "product_category": df.product_category,
    "customer_state": df.customer_state, "customer_zip3": df.customer_zip_code_prefix.str[:3],
    "seller_state": df.seller_state, "seller_zip3": df.seller_zip_code_prefix.str[:3],
    "same_state": (df.customer_state == df.seller_state).astype(int),
    "payment_type": df.payment_type, "payment_installments": df.payment_installments,
    "n_payments": df.n_payments,
    "is_late": df.is_late,
}).sort_values("purchase_ts").reset_index(drop=True)

train = out[out.purchase_ts < SPLIT_DATE]
test = out[out.purchase_ts >= SPLIT_DATE]
out.to_csv(OUT / "olist_late_full.csv", index=False)
# Autofit input: no order_id (ID column). purchase_ts kept so Autofit can build time-ordered folds.
train.drop(columns=["order_id"]).to_csv(OUT / "train.csv", index=False)
test.drop(columns=["order_id"]).to_csv(OUT / "test.csv", index=False)
sample = test.sample(n=100, random_state=42).sort_values("purchase_ts")
sample.drop(columns=["is_late"]).to_csv(OUT / "sample_incoming_orders.csv", index=False)
sample[["order_id", "is_late"]].to_csv(OUT / "sample_incoming_orders_labels.csv", index=False)

def stats(name, d):
    print(f"{name}: rows={len(d)} purchase_ts {d.purchase_ts.min()} -> {d.purchase_ts.max()} "
          f"is_late_rate={d.is_late.mean():.4f} positives={int(d.is_late.sum())}")
stats("full", out); stats("train", train); stats("test", test)
print("sample_incoming_orders rows:", len(sample))
print("columns (%d):" % len(out.columns), ", ".join(out.columns))
nulls = out.isna().mean()
print("null rates >0:", {k: round(v, 4) for k, v in nulls[nulls > 0].items()})
