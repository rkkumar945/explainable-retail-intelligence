-- Phase 2: Daily, Weekly, and Monthly Revenue, Cost, Profit, Loss, and Margin

CREATE OR REPLACE TABLE kpi_daily AS
SELECT
    f.order_date,
    d.year_month,
    COUNT(DISTINCT f.order_id) AS orders,
    SUM(f.quantity) AS units_sold,
    ROUND(SUM(f.gross_revenue), 2) AS gross_revenue,
    ROUND(SUM(f.discount_amount), 2) AS discount_amount,
    ROUND(SUM(f.return_value), 2) AS return_loss,
    ROUND(SUM(f.revenue), 2) AS revenue,
    ROUND(SUM(f.cost), 2) AS cost,
    ROUND(SUM(f.profit), 2) AS profit,
    ROUND(CASE WHEN SUM(f.profit) < 0 THEN ABS(SUM(f.profit)) ELSE 0 END, 2) AS net_loss,
    ROUND(100.0 * SUM(f.profit) / NULLIF(SUM(f.revenue), 0), 2) AS margin_pct,
    ROUND(100.0 * SUM(f.return_flag) / NULLIF(COUNT(*), 0), 2) AS return_rate_pct
FROM fact_orders f
JOIN dim_date d ON f.date_key = d.date_key
GROUP BY f.order_date, d.year_month
ORDER BY f.order_date;

CREATE OR REPLACE TABLE kpi_weekly AS
SELECT
    d.year_week,
    MIN(f.order_date) AS week_start,
    MAX(f.order_date) AS week_end,
    COUNT(DISTINCT f.order_id) AS orders,
    SUM(f.quantity) AS units_sold,
    ROUND(SUM(f.revenue), 2) AS revenue,
    ROUND(SUM(f.cost), 2) AS cost,
    ROUND(SUM(f.profit), 2) AS profit,
    ROUND(CASE WHEN SUM(f.profit) < 0 THEN ABS(SUM(f.profit)) ELSE 0 END, 2) AS net_loss,
    ROUND(100.0 * SUM(f.profit) / NULLIF(SUM(f.revenue), 0), 2) AS margin_pct,
    ROUND(100.0 * AVG(f.discount), 2) AS avg_discount_pct,
    ROUND(100.0 * SUM(f.return_flag) / NULLIF(COUNT(*), 0), 2) AS return_rate_pct
FROM fact_orders f
JOIN dim_date d ON f.date_key = d.date_key
GROUP BY d.year_week
ORDER BY week_start;

CREATE OR REPLACE TABLE kpi_monthly AS
SELECT
    d.year_month,
    ANY_VALUE(d.month_label) AS month_label,
    COUNT(DISTINCT f.order_id) AS orders,
    COUNT(DISTINCT f.customer_id) AS active_customers,
    SUM(f.quantity) AS units_sold,
    ROUND(SUM(f.gross_revenue), 2) AS gross_revenue,
    ROUND(SUM(f.discount_amount), 2) AS discount_amount,
    ROUND(SUM(f.return_value), 2) AS return_loss,
    ROUND(SUM(f.revenue), 2) AS revenue,
    ROUND(SUM(f.cost), 2) AS cost,
    ROUND(SUM(f.profit), 2) AS profit,
    ROUND(CASE WHEN SUM(f.profit) < 0 THEN ABS(SUM(f.profit)) ELSE 0 END, 2) AS net_loss,
    ROUND(100.0 * SUM(f.profit) / NULLIF(SUM(f.revenue), 0), 2) AS margin_pct,
    ROUND(100.0 * AVG(f.discount), 2) AS avg_discount_pct,
    ROUND(100.0 * SUM(f.return_flag) / NULLIF(COUNT(*), 0), 2) AS return_rate_pct
FROM fact_orders f
JOIN dim_date d ON f.date_key = d.date_key
GROUP BY d.year_month
ORDER BY d.year_month;
