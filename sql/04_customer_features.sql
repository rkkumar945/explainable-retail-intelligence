-- Phase 2: Customer Table (Recency, Frequency, Monetary, AOV, Return Rate, Discount Usage, Inter-Order Days, Tenure)

CREATE OR REPLACE TABLE customer_summary AS
WITH max_dt AS (
    SELECT MAX(order_date) AS ref_date FROM fact_orders
),
cust_orders AS (
    SELECT
        customer_id,
        order_date,
        LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date) AS prev_order_date
    FROM (
        SELECT DISTINCT customer_id, order_id, order_date FROM fact_orders
    )
),
cust_gaps AS (
    SELECT
        customer_id,
        AVG(DATEDIFF('day', prev_order_date, order_date)) AS avg_days_between_orders
    FROM cust_orders
    WHERE prev_order_date IS NOT NULL
    GROUP BY customer_id
)
SELECT
    f.customer_id,
    c.primary_region AS region,
    c.preferred_payment_method AS payment_method,
    MIN(f.order_date) AS first_order_date,
    MAX(f.order_date) AS last_order_date,
    DATEDIFF('day', MAX(f.order_date), (SELECT ref_date FROM max_dt)) AS recency_days,
    COUNT(DISTINCT f.order_id) AS frequency,
    ROUND(SUM(f.revenue), 2) AS monetary,
    ROUND(SUM(f.profit), 2) AS total_profit,
    ROUND(SUM(f.revenue) / NULLIF(COUNT(DISTINCT f.order_id), 0), 2) AS avg_order_value,
    ROUND(AVG(f.return_flag), 4) AS return_rate,
    ROUND(AVG(f.discount), 4) AS discount_usage,
    ROUND(COALESCE(g.avg_days_between_orders, 0), 1) AS avg_days_between_orders,
    DATEDIFF('day', MIN(f.order_date), (SELECT ref_date FROM max_dt)) + 1 AS tenure_days
FROM fact_orders f
JOIN dim_customer c ON f.customer_id = c.customer_id
LEFT JOIN cust_gaps g ON f.customer_id = g.customer_id
GROUP BY f.customer_id, c.primary_region, c.preferred_payment_method, g.avg_days_between_orders
ORDER BY monetary DESC;
