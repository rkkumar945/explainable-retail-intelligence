-- Phase 2: Product, Category, and Region Performance

CREATE OR REPLACE TABLE perf_product AS
SELECT
    p.product_id,
    p.product_name,
    p.category,
    COUNT(DISTINCT f.order_id) AS orders,
    SUM(f.quantity) AS units_sold,
    ROUND(SUM(f.revenue), 2) AS revenue,
    ROUND(SUM(f.cost), 2) AS cost,
    ROUND(SUM(f.profit), 2) AS profit,
    ROUND(100.0 * SUM(f.profit) / NULLIF(SUM(f.revenue), 0), 2) AS margin_pct,
    ROUND(100.0 * AVG(f.discount), 2) AS avg_discount_pct,
    ROUND(100.0 * SUM(f.return_flag) / NULLIF(COUNT(*), 0), 2) AS return_rate_pct
FROM fact_orders f
JOIN dim_product p ON f.product_id = p.product_id
GROUP BY p.product_id, p.product_name, p.category
ORDER BY profit DESC;

CREATE OR REPLACE TABLE perf_category AS
SELECT
    p.category,
    COUNT(DISTINCT f.order_id) AS orders,
    SUM(f.quantity) AS units_sold,
    ROUND(SUM(f.revenue), 2) AS revenue,
    ROUND(SUM(f.cost), 2) AS cost,
    ROUND(SUM(f.profit), 2) AS profit,
    ROUND(100.0 * SUM(f.profit) / NULLIF(SUM(f.revenue), 0), 2) AS margin_pct,
    ROUND(100.0 * SUM(f.return_flag) / NULLIF(COUNT(*), 0), 2) AS return_rate_pct
FROM fact_orders f
JOIN dim_product p ON f.product_id = p.product_id
GROUP BY p.category
ORDER BY profit DESC;

CREATE OR REPLACE TABLE perf_region AS
SELECT
    f.region,
    COUNT(DISTINCT f.order_id) AS orders,
    COUNT(DISTINCT f.customer_id) AS customers,
    SUM(f.quantity) AS units_sold,
    ROUND(SUM(f.revenue), 2) AS revenue,
    ROUND(SUM(f.cost), 2) AS cost,
    ROUND(SUM(f.profit), 2) AS profit,
    ROUND(100.0 * SUM(f.profit) / NULLIF(SUM(f.revenue), 0), 2) AS margin_pct,
    ROUND(100.0 * SUM(f.return_flag) / NULLIF(COUNT(*), 0), 2) AS return_rate_pct
FROM fact_orders f
GROUP BY f.region
ORDER BY profit DESC;
