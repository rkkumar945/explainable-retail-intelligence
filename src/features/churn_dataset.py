"""Phase 4: Leakage-free time-windowed churn feature & label builder."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import duckdb
import numpy as np
import pandas as pd

from src.utils.logging_config import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "total_profit",
    "avg_order_value",
    "return_rate",
    "discount_usage",
    "avg_days_between_orders",
    "tenure_days",
    "orders_last_30d",
    "orders_last_60d",
    "spend_trend_ratio",
]

CATEGORICAL_FEATURES = ["region", "payment_method"]


def analyze_purchase_cycle(db_path: str) -> Dict[str, float]:
    """Compute empirical inter-purchase interval stats to justify churn horizon."""
    con = duckdb.connect(db_path, read_only=True)
    gaps = con.execute(
        """
        WITH cust_orders AS (
            SELECT DISTINCT customer_id, order_id, order_date
            FROM fact_orders
        ),
        lagged AS (
            SELECT
                customer_id,
                DATEDIFF('day', LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date), order_date) AS gap_days
            FROM cust_orders
        )
        SELECT gap_days FROM lagged WHERE gap_days IS NOT NULL AND gap_days > 0
        """
    ).df()["gap_days"]
    con.close()

    if gaps.empty:
        return {"median_gap": 30.0, "p75_gap": 45.0, "p90_gap": 60.0, "mean_gap": 35.0}

    return {
        "median_gap": round(float(gaps.median()), 1),
        "p75_gap": round(float(gaps.quantile(0.75)), 1),
        "p90_gap": round(float(gaps.quantile(0.90)), 1),
        "mean_gap": round(float(gaps.mean()), 1),
    }


def build_cutoff_dataset(
    db_path: str,
    cutoff_date: pd.Timestamp,
    horizon_days: int = 60,
    min_history_days: int = 30,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build strictly leakage-free features (< cutoff_date) and labels (>= cutoff_date).

    Customers must have at least 1 order before cutoff_date and tenure >= min_history_days
    (or active before cutoff - min_history_days) so features are meaningful.
    Label churn=1 if customer places 0 orders in [cutoff_date, cutoff_date + horizon_days).
    """
    cutoff_str = cutoff_date.strftime("%Y-%m-%d")
    horizon_end_str = (cutoff_date + pd.Timedelta(days=horizon_days)).strftime("%Y-%m-%d")
    hist_30_str = (cutoff_date - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    hist_60_str = (cutoff_date - pd.Timedelta(days=60)).strftime("%Y-%m-%d")

    con = duckdb.connect(db_path, read_only=True)
    df = con.execute(
        f"""
        WITH pre_cutoff AS (
            SELECT *
            FROM fact_orders
            WHERE order_date < DATE '{cutoff_str}'
        ),
        post_cutoff AS (
            SELECT DISTINCT customer_id, 1 AS returned_in_horizon
            FROM fact_orders
            WHERE order_date >= DATE '{cutoff_str}'
              AND order_date < DATE '{horizon_end_str}'
        ),
        cust_ord_dates AS (
            SELECT DISTINCT customer_id, order_id, order_date
            FROM pre_cutoff
        ),
        cust_gaps AS (
            SELECT
                customer_id,
                AVG(DATEDIFF('day', prev_dt, order_date)) AS avg_days_between_orders
            FROM (
                SELECT
                    customer_id,
                    order_date,
                    LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date) AS prev_dt
                FROM cust_ord_dates
            )
            WHERE prev_dt IS NOT NULL
            GROUP BY customer_id
        )
        SELECT
            f.customer_id,
            ANY_VALUE(f.region) AS region,
            ANY_VALUE(f.payment_method) AS payment_method,
            MAX(f.order_date) AS feature_max_order_date,
            DATEDIFF('day', MAX(f.order_date), DATE '{cutoff_str}') AS recency_days,
            COUNT(DISTINCT f.order_id) AS frequency,
            ROUND(SUM(f.revenue), 2) AS monetary,
            ROUND(SUM(f.profit), 2) AS total_profit,
            ROUND(SUM(f.revenue) / NULLIF(COUNT(DISTINCT f.order_id), 0), 2) AS avg_order_value,
            ROUND(AVG(f.return_flag), 4) AS return_rate,
            ROUND(AVG(f.discount), 4) AS discount_usage,
            ROUND(COALESCE(g.avg_days_between_orders, 0), 1) AS avg_days_between_orders,
            DATEDIFF('day', MIN(f.order_date), DATE '{cutoff_str}') + 1 AS tenure_days,
            COUNT(DISTINCT CASE WHEN f.order_date >= DATE '{hist_30_str}' THEN f.order_id END) AS orders_last_30d,
            COUNT(DISTINCT CASE WHEN f.order_date >= DATE '{hist_60_str}' THEN f.order_id END) AS orders_last_60d,
            ROUND(
                SUM(CASE WHEN f.order_date >= DATE '{hist_30_str}' THEN f.revenue ELSE 0 END)
                / NULLIF(SUM(CASE WHEN f.order_date < DATE '{hist_30_str}' AND f.order_date >= DATE '{hist_60_str}' THEN f.revenue ELSE 0 END) + 1.0, 0),
                3
            ) AS spend_trend_ratio,
            CASE WHEN p.returned_in_horizon IS NULL THEN 1 ELSE 0 END AS churned
        FROM pre_cutoff f
        LEFT JOIN cust_gaps g ON f.customer_id = g.customer_id
        LEFT JOIN post_cutoff p ON f.customer_id = p.customer_id
        GROUP BY f.customer_id, g.avg_days_between_orders, p.returned_in_horizon
        HAVING DATEDIFF('day', MIN(f.order_date), DATE '{cutoff_str}') >= {min_history_days}
           AND DATEDIFF('day', MAX(f.order_date), DATE '{cutoff_str}') <= {horizon_days}
        """
    ).df()
    con.close()

    meta = {
        "cutoff_date": cutoff_str,
        "horizon_end_date": horizon_end_str,
        "rows": int(len(df)),
        "churn_rate": round(float(df["churned"].mean()), 4) if len(df) else 0.0,
        "max_feature_date": str(pd.to_datetime(df["feature_max_order_date"]).max().date()) if len(df) else None,
    }
    logger.info(
        "Built cutoff dataset (%s -> %s): %d active customers, churn_rate=%.2f%%",
        cutoff_str,
        horizon_end_str,
        meta["rows"],
        meta["churn_rate"] * 100,
    )
    return df, meta


def build_scoring_snapshot(db_path: str, horizon_days: int = 60) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build current snapshot at max_date: split into active (at-risk scoring) and already-churned."""
    con = duckdb.connect(db_path, read_only=True)
    max_dt = pd.Timestamp(con.execute("SELECT MAX(order_date) FROM fact_orders").fetchone()[0])
    cutoff_str = (max_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    hist_30_str = (max_dt - pd.Timedelta(days=29)).strftime("%Y-%m-%d")
    hist_60_str = (max_dt - pd.Timedelta(days=59)).strftime("%Y-%m-%d")

    df = con.execute(
        f"""
        WITH cust_ord_dates AS (
            SELECT DISTINCT customer_id, order_id, order_date FROM fact_orders
        ),
        cust_gaps AS (
            SELECT
                customer_id,
                AVG(DATEDIFF('day', prev_dt, order_date)) AS avg_days_between_orders
            FROM (
                SELECT customer_id, order_date,
                       LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date) AS prev_dt
                FROM cust_ord_dates
            )
            WHERE prev_dt IS NOT NULL
            GROUP BY customer_id
        )
        SELECT
            f.customer_id,
            ANY_VALUE(f.region) AS region,
            ANY_VALUE(f.payment_method) AS payment_method,
            MAX(f.order_date) AS last_order_date,
            DATEDIFF('day', MAX(f.order_date), DATE '{cutoff_str}') AS recency_days,
            COUNT(DISTINCT f.order_id) AS frequency,
            ROUND(SUM(f.revenue), 2) AS monetary,
            ROUND(SUM(f.profit), 2) AS total_profit,
            ROUND(SUM(f.revenue) / NULLIF(COUNT(DISTINCT f.order_id), 0), 2) AS avg_order_value,
            ROUND(AVG(f.return_flag), 4) AS return_rate,
            ROUND(AVG(f.discount), 4) AS discount_usage,
            ROUND(COALESCE(g.avg_days_between_orders, 0), 1) AS avg_days_between_orders,
            DATEDIFF('day', MIN(f.order_date), DATE '{cutoff_str}') + 1 AS tenure_days,
            COUNT(DISTINCT CASE WHEN f.order_date >= DATE '{hist_30_str}' THEN f.order_id END) AS orders_last_30d,
            COUNT(DISTINCT CASE WHEN f.order_date >= DATE '{hist_60_str}' THEN f.order_id END) AS orders_last_60d,
            ROUND(
                SUM(CASE WHEN f.order_date >= DATE '{hist_30_str}' THEN f.revenue ELSE 0 END)
                / NULLIF(SUM(CASE WHEN f.order_date < DATE '{hist_30_str}' AND f.order_date >= DATE '{hist_60_str}' THEN f.revenue ELSE 0 END) + 1.0, 0),
                3
            ) AS spend_trend_ratio
        FROM fact_orders f
        LEFT JOIN cust_gaps g ON f.customer_id = g.customer_id
        GROUP BY f.customer_id, g.avg_days_between_orders
        """
    ).df()
    con.close()

    active_df = df[df["recency_days"] <= horizon_days].copy().reset_index(drop=True)
    already_churned_df = df[df["recency_days"] > horizon_days].copy().reset_index(drop=True)
    return active_df, already_churned_df
