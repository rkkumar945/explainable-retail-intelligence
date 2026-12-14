"""Data quality audit, cleaning, financial metric derivation, and health reporting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)


def clean_and_audit_orders(
    df: pd.DataFrame,
    is_cost_estimated: bool = False,
    output_dir: str | Path = "data/processed",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit raw retail data, fix anomalies with full logging, and compute financial columns.

    Financial reconciliation formulas:
      - gross_revenue   = quantity * unit_price
      - discount_amount = gross_revenue * discount
      - return_value    = (gross_revenue - discount_amount) * return_flag
      - revenue         = (gross_revenue - discount_amount) * (1 - return_flag)
      - cost            = (quantity * cost_price) * (1 - return_flag)
                          + (0.20 * quantity * cost_price) * return_flag
      - profit          = revenue - cost
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    initial_rows = len(df)
    fixes_log: List[str] = []

    # 1. Missing values audit
    missing_before = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().any()}
    logger.info("Missing values before cleaning: %s", missing_before)

    # Drop rows missing critical identifiers or date/price/qty
    critical_cols = ["order_id", "order_date", "customer_id", "product_id", "quantity", "unit_price"]
    before = len(df)
    df = df.dropna(subset=critical_cols)
    dropped_missing = before - len(df)
    if dropped_missing > 0:
        msg = f"Dropped {dropped_missing} rows with missing critical fields ({critical_cols})."
        fixes_log.append(msg)
        logger.info(msg)

    # Fill non-critical string nulls
    for col, default in [("product_name", "Unknown Product"), ("category", "General"), ("region", "Unknown"), ("payment_method", "Unknown")]:
        if col in df.columns:
            if str(df[col].dtype) == "category":
                if default not in df[col].cat.categories:
                    df[col] = df[col].cat.add_categories([default])
            n_na = int(df[col].isna().sum())
            if n_na > 0:
                df[col] = df[col].fillna(default)
                msg = f"Filled {n_na} missing values in '{col}' with '{default}'."
                fixes_log.append(msg)
                logger.info(msg)

    # 2. Duplicates audit & removal
    before = len(df)
    df = df.drop_duplicates(subset=["order_id", "product_id", "order_date"])
    dropped_dups = before - len(df)
    if dropped_dups > 0:
        msg = f"Removed {dropped_dups} duplicate order-product rows."
        fixes_log.append(msg)
        logger.info(msg)

    # 3. Negative / invalid values audit
    neg_qty = int((df["quantity"] <= 0).sum())
    neg_price = int((df["unit_price"] <= 0).sum())
    invalid_disc = int(((df["discount"] < 0) | (df["discount"] > 0.95)).sum())
    neg_cost = int((df["cost_price"] < 0).sum())

    if neg_qty > 0:
        df = df[df["quantity"] > 0]
        msg = f"Removed {neg_qty} rows with quantity <= 0."
        fixes_log.append(msg)
        logger.info(msg)

    if neg_price > 0:
        df = df[df["unit_price"] > 0]
        msg = f"Removed {neg_price} rows with unit_price <= 0."
        fixes_log.append(msg)
        logger.info(msg)

    if invalid_disc > 0:
        df["discount"] = df["discount"].clip(0.0, 0.95)
        msg = f"Clipped {invalid_disc} rows with discount outside [0, 0.95]."
        fixes_log.append(msg)
        logger.info(msg)

    if neg_cost > 0:
        df["cost_price"] = df["cost_price"].clip(lower=0.0)
        msg = f"Clipped {neg_cost} rows with negative cost_price to 0."
        fixes_log.append(msg)
        logger.info(msg)

    # 4. Outlier detection (99.9th percentile on quantity & unit_price — log & cap extreme qty > 100)
    qty_p999 = float(df["quantity"].quantile(0.999))
    price_p999 = float(df["unit_price"].quantile(0.999))
    extreme_qty = int((df["quantity"] > max(100, qty_p999 * 3)).sum())
    if extreme_qty > 0:
        cap_val = int(max(100, qty_p999 * 3))
        df["quantity"] = df["quantity"].clip(upper=cap_val)
        msg = f"Capped {extreme_qty} extreme quantity outliers at {cap_val}."
        fixes_log.append(msg)
        logger.info(msg)

    # 5. Derive financial columns (float32/float64 safe)
    qty = df["quantity"].astype(np.float64)
    price = df["unit_price"].astype(np.float64)
    disc = df["discount"].astype(np.float64)
    cost_u = df["cost_price"].astype(np.float64)
    ret = df["return_flag"].astype(np.float64)

    gross_rev = qty * price
    disc_amt = gross_rev * disc
    net_sales = gross_rev - disc_amt
    return_val = net_sales * ret
    revenue = net_sales * (1.0 - ret)
    cost = (qty * cost_u) * (1.0 - ret) + (0.20 * qty * cost_u) * ret
    profit = revenue - cost

    df["gross_revenue"] = np.round(gross_rev, 2)
    df["discount_amount"] = np.round(disc_amt, 2)
    df["return_value"] = np.round(return_val, 2)
    df["revenue"] = np.round(revenue, 2)
    df["cost"] = np.round(cost, 2)
    df["profit"] = np.round(profit, 2)
    df["is_cost_estimated"] = bool(is_cost_estimated)

    # 6. Date range & summary
    min_date = df["order_date"].min()
    max_date = df["order_date"].max()
    health_report: Dict[str, Any] = {
        "initial_rows": int(initial_rows),
        "clean_rows": int(len(df)),
        "rows_removed": int(initial_rows - len(df)),
        "retention_pct": round(100.0 * len(df) / max(1, initial_rows), 2),
        "missing_values_before": missing_before,
        "duplicates_removed": int(dropped_dups),
        "negative_quantity_removed": int(neg_qty),
        "negative_price_removed": int(neg_price),
        "outliers_qty_p999": round(qty_p999, 2),
        "outliers_price_p999": round(price_p999, 2),
        "date_range": {
            "min_date": str(min_date.date()) if pd.notna(min_date) else None,
            "max_date": str(max_date.date()) if pd.notna(max_date) else None,
            "days": int((max_date - min_date).days) + 1 if pd.notna(min_date) else 0,
        },
        "is_cost_estimated": bool(is_cost_estimated),
        "total_revenue": round(float(df["revenue"].sum()), 2),
        "total_cost": round(float(df["cost"].sum()), 2),
        "total_profit": round(float(df["profit"].sum()), 2),
        "fixes_applied": fixes_log,
    }

    clean_parquet = out_dir / "clean_orders.parquet"
    df.to_parquet(clean_parquet, index=False)
    report_path = out_dir / "data_health_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(health_report, f, indent=2)

    logger.info(
        "Data Health Report saved: %d -> %d clean rows (%.2f%% retained). Total Revenue=%.2f, Profit=%.2f",
        initial_rows,
        len(df),
        health_report["retention_pct"],
        health_report["total_revenue"],
        health_report["total_profit"],
    )
    return df, health_report
