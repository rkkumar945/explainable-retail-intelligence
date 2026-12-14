-- Phase 2: Build Star Schema (fact_orders, dim_customer, dim_product, dim_date)

CREATE OR REPLACE TABLE fact_orders AS
SELECT
    order_id,
    CAST(order_date AS DATE) AS order_date,
    strftime(CAST(order_date AS DATE), '%Y%m%d')::INTEGER AS date_key,
    customer_id,
    product_id,
    quantity,
    unit_price,
    discount,
    cost_price,
    region,
    payment_method,
    return_flag,
    gross_revenue,
    discount_amount,
    return_value,
    revenue,
    cost,
    profit,
    is_cost_estimated
FROM clean_orders_source;

CREATE OR REPLACE TABLE dim_product AS
SELECT
    product_id,
    ANY_VALUE(product_name) AS product_name,
    ANY_VALUE(category) AS category,
    ROUND(AVG(unit_price), 2) AS avg_unit_price,
    ROUND(AVG(cost_price), 2) AS avg_cost_price
FROM clean_orders_source
GROUP BY product_id;

CREATE OR REPLACE TABLE dim_customer AS
SELECT
    customer_id,
    ANY_VALUE(region) AS primary_region,
    ANY_VALUE(payment_method) AS preferred_payment_method,
    MIN(CAST(order_date AS DATE)) AS first_order_date,
    MAX(CAST(order_date AS DATE)) AS last_order_date,
    COUNT(DISTINCT order_id) AS lifetime_orders
FROM clean_orders_source
GROUP BY customer_id;

CREATE OR REPLACE TABLE dim_date AS
SELECT DISTINCT
    CAST(order_date AS DATE) AS date_id,
    strftime(CAST(order_date AS DATE), '%Y%m%d')::INTEGER AS date_key,
    EXTRACT(YEAR FROM order_date)::INTEGER AS year,
    EXTRACT(MONTH FROM order_date)::INTEGER AS month,
    strftime(CAST(order_date AS DATE), '%Y-%m') AS year_month,
    strftime(CAST(order_date AS DATE), '%b %Y') AS month_label,
    EXTRACT(WEEK FROM order_date)::INTEGER AS week_of_year,
    strftime(CAST(order_date AS DATE), '%Y-W%W') AS year_week,
    EXTRACT(DOW FROM order_date)::INTEGER AS day_of_week,
    strftime(CAST(order_date AS DATE), '%A') AS day_name
FROM clean_orders_source
ORDER BY date_id;
