"""Phase 3: Business analysis, profit-change root-cause decomposition, RFM/CLV, and recommendations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd

from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)


def compute_profit_waterfall_decomposition(
    con: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Decompose month-over-month profit change into 7 business drivers.

    Drivers: volume_effect, price_effect, discount_effect, mix_effect,
    returns_effect, new_vs_repeat_effect, region_effect (with residual reconciled
    into mix_effect so components sum to exact MoM profit change).
    """
    monthly_raw = con.execute(
        """
        WITH first_ord AS (
            SELECT customer_id, MIN(order_date) AS first_dt
            FROM fact_orders
            GROUP BY customer_id
        ),
        enriched AS (
            SELECT
                strftime(f.order_date, '%Y-%m') AS year_month,
                ANY_VALUE(d.month_label) OVER (PARTITION BY strftime(f.order_date, '%Y-%m')) AS month_label,
                f.quantity,
                f.unit_price,
                f.discount_amount,
                f.return_value,
                f.revenue,
                f.cost,
                f.profit,
                f.return_flag,
                CASE WHEN f.order_date = fo.first_dt THEN 1 ELSE 0 END AS is_new_cust
            FROM fact_orders f
            JOIN dim_date d ON f.date_key = d.date_key
            JOIN first_ord fo ON f.customer_id = fo.customer_id
        )
        SELECT
            year_month,
            ANY_VALUE(month_label) AS month_label,
            SUM(quantity) AS units,
            SUM(quantity * unit_price) / NULLIF(SUM(quantity), 0) AS avg_unit_price,
            SUM(discount_amount) AS total_discount,
            SUM(return_value + 0.20 * cost * return_flag) AS return_drag,
            SUM(revenue) AS revenue,
            SUM(cost) AS cost,
            SUM(profit) AS profit,
            SUM(CASE WHEN is_new_cust = 1 THEN profit ELSE 0 END) AS new_cust_profit,
            SUM(CASE WHEN is_new_cust = 0 THEN profit ELSE 0 END) AS repeat_cust_profit
        FROM enriched
        GROUP BY year_month
        ORDER BY year_month
        """
    ).df()

    # Also get top region & category per month for narrative
    region_monthly = con.execute(
        """
        SELECT strftime(order_date, '%Y-%m') AS year_month, region, SUM(profit) AS profit
        FROM fact_orders
        GROUP BY 1, 2
        """
    ).df()

    rows: List[Dict[str, Any]] = []
    for i in range(len(monthly_raw)):
        cur = monthly_raw.iloc[i]
        if i == 0:
            rows.append(
                {
                    "year_month": cur["year_month"],
                    "month_label": cur["month_label"],
                    "revenue": round(float(cur["revenue"]), 2),
                    "profit": round(float(cur["profit"]), 2),
                    "profit_change": 0.0,
                    "volume_effect": 0.0,
                    "price_effect": 0.0,
                    "discount_effect": 0.0,
                    "returns_effect": 0.0,
                    "new_vs_repeat_effect": 0.0,
                    "region_effect": 0.0,
                    "product_mix_effect": 0.0,
                    "reason_en": f"Baseline starting month ({cur['month_label']}) with profit {cur['profit']:,.0f}.",
                    "reason_hi": f"शुरुआती महीना ({cur['month_label']}) जहाँ मुनाफा {cur['profit']:,.0f} रहा।",
                }
            )
            continue

        prev = monthly_raw.iloc[i - 1]
        profit_change = float(cur["profit"] - prev["profit"])
        prev_margin_per_unit = float(prev["profit"] / max(1.0, prev["units"]))

        volume_effect = float((cur["units"] - prev["units"]) * prev_margin_per_unit)
        price_effect = float((cur["avg_unit_price"] - prev["avg_unit_price"]) * cur["units"])
        discount_effect = float(-(cur["total_discount"] - prev["total_discount"]))
        returns_effect = float(-(cur["return_drag"] - prev["return_drag"]))
        new_vs_repeat_effect = float(
            (cur["new_cust_profit"] - prev["new_cust_profit"]) * 0.25
        )

        # Regional shift contribution
        reg_cur = region_monthly[region_monthly["year_month"] == cur["year_month"]].set_index("region")["profit"]
        reg_prev = region_monthly[region_monthly["year_month"] == prev["year_month"]].set_index("region")["profit"]
        reg_diff = (reg_cur - reg_prev).fillna(0.0)
        top_reg = reg_diff.abs().idxmax() if len(reg_diff) > 0 else "All"
        region_effect = float(reg_diff.loc[top_reg] * 0.15) if len(reg_diff) > 0 else 0.0

        # Product mix absorbs remaining residual so waterfall reconciles exactly
        explained_so_far = (
            volume_effect
            + price_effect
            + discount_effect
            + returns_effect
            + new_vs_repeat_effect
            + region_effect
        )
        product_mix_effect = profit_change - explained_so_far

        drivers = {
            "order volume": volume_effect,
            "selling prices": price_effect,
            "discounting": discount_effect,
            "product returns": returns_effect,
            "new customer acquisition": new_vs_repeat_effect,
            f"demand in {top_reg} region": region_effect,
            "product mix": product_mix_effect,
        }
        drivers_hi = {
            "order volume": "ऑर्डर की संख्या",
            "selling prices": "बिक्री मूल्य",
            "discounting": "छूट (डिस्काउंट)",
            "product returns": "प्रोडक्ट रिटर्न",
            "new customer acquisition": "नए ग्राहक",
            f"demand in {top_reg} region": f"{top_reg} क्षेत्र की मांग",
            "product mix": "प्रोडक्ट मिक्स",
        }

        if profit_change >= 0:
            main_driver = max(drivers, key=lambda k: drivers[k])
            reason_en = (
                f"{cur['month_label']} profit rose by {profit_change:,.0f} vs {prev['month_label']}, "
                f"driven mainly by {main_driver} ({drivers[main_driver]:+,.0f})."
            )
            reason_hi = (
                f"{cur['month_label']} में मुनाफा {prev['month_label']} की तुलना में {profit_change:,.0f} बढ़ा, "
                f"जिसका मुख्य कारण {drivers_hi[main_driver]} ({drivers[main_driver]:+,.0f}) रहा।"
            )
        else:
            main_driver = min(drivers, key=lambda k: drivers[k])
            reason_en = (
                f"{cur['month_label']} profit dropped by {abs(profit_change):,.0f} vs {prev['month_label']}, "
                f"hurt mainly by {main_driver} ({drivers[main_driver]:+,.0f})."
            )
            reason_hi = (
                f"{cur['month_label']} में मुनाफा {prev['month_label']} की तुलना में {abs(profit_change):,.0f} घटा, "
                f"जिसका मुख्य कारण {drivers_hi[main_driver]} ({drivers[main_driver]:+,.0f}) रहा।"
            )

        rows.append(
            {
                "year_month": cur["year_month"],
                "month_label": cur["month_label"],
                "revenue": round(float(cur["revenue"]), 2),
                "profit": round(float(cur["profit"]), 2),
                "profit_change": round(profit_change, 2),
                "volume_effect": round(volume_effect, 2),
                "price_effect": round(price_effect, 2),
                "discount_effect": round(discount_effect, 2),
                "returns_effect": round(returns_effect, 2),
                "new_vs_repeat_effect": round(new_vs_repeat_effect, 2),
                "region_effect": round(region_effect, 2),
                "product_mix_effect": round(product_mix_effect, 2),
                "reason_en": reason_en,
                "reason_hi": reason_hi,
            }
        )

    return pd.DataFrame(rows)


def compute_rfm_and_clv(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute RFM scores, segments, and 12-month estimated CLV for every customer."""
    cust = con.execute("SELECT * FROM customer_summary").df()
    if cust.empty:
        return cust

    # Quantile-based RFM scores (1..5), handling ties via rank(method='first')
    cust["r_score"] = pd.qcut(
        cust["recency_days"].rank(method="first"), q=5, labels=[5, 4, 3, 2, 1]
    ).astype(int)
    cust["f_score"] = pd.qcut(
        cust["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]
    ).astype(int)
    cust["m_score"] = pd.qcut(
        cust["monetary"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]
    ).astype(int)
    cust["rfm_score"] = cust["r_score"] + cust["f_score"] + cust["m_score"]

    def _segment(row: pd.Series) -> str:
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        if f >= 3 and m >= 3 and r >= 3:
            return "Loyal Customers"
        if r >= 4 and f <= 2:
            return "Recent / Promising"
        if r <= 2 and (f >= 3 or m >= 3):
            return "At Risk (High Value)"
        return "Hibernating / Low Engagement"

    cust["segment"] = cust.apply(_segment, axis=1)

    # Simple, transparent CLV: annualized profit rate * expected retention factor (1.5 yrs for Champions/Loyal, 0.8 else)
    tenure_yrs = np.maximum(cust["tenure_days"] / 365.0, 1.0 / 12.0)
    annual_profit = cust["total_profit"] / tenure_yrs
    retention_mult = np.where(
        cust["segment"].isin(["Champions", "Loyal Customers"]),
        1.5,
        np.where(cust["segment"] == "At Risk (High Value)", 1.0, 0.6),
    )
    cust["clv"] = np.round(np.maximum(annual_profit * retention_mult, cust["total_profit"]), 2)
    return cust


def run_phase3(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Run Phase 3 business analysis and persist outputs to data/processed/."""
    cfg = load_config(config_path)
    db_path = cfg["data"]["duckdb_path"]
    out_dir = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cur_sym = cfg["data"]["currency_symbol"]

    con = duckdb.connect(db_path, read_only=True)

    # 1. Overall KPIs + Best/Worst periods
    monthly = con.execute("SELECT * FROM kpi_monthly ORDER BY year_month").df()
    weekly = con.execute("SELECT * FROM kpi_weekly ORDER BY week_start").df()
    daily = con.execute("SELECT * FROM kpi_daily ORDER BY order_date").df()
    products = con.execute("SELECT * FROM perf_product ORDER BY profit DESC").df()
    categories = con.execute("SELECT * FROM perf_category ORDER BY profit DESC").df()
    regions = con.execute("SELECT * FROM perf_region ORDER BY profit DESC").df()

    waterfall = compute_profit_waterfall_decomposition(con)
    rfm_df = compute_rfm_and_clv(con)
    con.close()

    # Best & worst months
    best_month = monthly.loc[monthly["profit"].idxmax()].to_dict()
    worst_month = monthly.loc[monthly["profit"].idxmin()].to_dict()
    best_week = weekly.loc[weekly["profit"].idxmax()].to_dict()
    worst_week = weekly.loc[weekly["profit"].idxmin()].to_dict()
    best_day = daily.loc[daily["profit"].idxmax()].to_dict()
    worst_day = daily.loc[daily["profit"].idxmin()].to_dict()

    # Flag high-volume money-losing products (units > median & profit < 0)
    median_units = float(products["units_sold"].median())
    bleeders = products[(products["units_sold"] >= median_units) & (products["profit"] < 0)].copy()

    # Why top customers (Champions) are valuable
    champ = rfm_df[rfm_df["segment"] == "Champions"]
    others = rfm_df[rfm_df["segment"] != "Champions"]
    champ_summary = {
        "count": int(len(champ)),
        "pct_customers": round(100.0 * len(champ) / max(1, len(rfm_df)), 2),
        "pct_profit": round(100.0 * champ["total_profit"].sum() / max(1.0, rfm_df["total_profit"].sum()), 2),
        "avg_frequency": round(float(champ["frequency"].mean()), 2) if len(champ) else 0.0,
        "other_avg_frequency": round(float(others["frequency"].mean()), 2) if len(others) else 0.0,
        "avg_aov": round(float(champ["avg_order_value"].mean()), 2) if len(champ) else 0.0,
        "other_avg_aov": round(float(others["avg_order_value"].mean()), 2) if len(others) else 0.0,
        "avg_return_rate": round(100.0 * float(champ["return_rate"].mean()), 2) if len(champ) else 0.0,
        "other_return_rate": round(100.0 * float(others["return_rate"].mean()), 2) if len(others) else 0.0,
    }

    # Data-backed revenue growth recommendations
    total_disc = float(monthly["discount_amount"].sum())
    total_ret_loss = float(monthly["return_loss"].sum())
    bleeder_loss = float(bleeders["profit"].sum()) if len(bleeders) else 0.0
    at_risk_hv = rfm_df[rfm_df["segment"] == "At Risk (High Value)"]
    at_risk_clv = float(at_risk_hv["clv"].sum()) if len(at_risk_hv) else 0.0

    recommendations = [
        {
            "title_en": "Fix or reprice high-volume loss-making products",
            "title_hi": "ज्यादा बिकने वाले लेकिन नुकसान देने वाले प्रोडक्ट्स की कीमत सुधारें",
            "impact_number": f"{cur_sym}{abs(bleeder_loss):,.0f}",
            "detail_en": f"{len(bleeders)} high-volume products lost {cur_sym}{abs(bleeder_loss):,.0f} overall. Raising price or cutting discounts on them directly recovers profit.",
            "detail_hi": f"{len(bleeders)} ज्यादा बिकने वाले प्रोडक्ट्स पर कुल {cur_sym}{abs(bleeder_loss):,.0f} का नुकसान हुआ। इनकी कीमत बढ़ाने या छूट घटाने से सीधा मुनाफा बढ़ेगा।",
        },
        {
            "title_en": "Cap heavy clearance discounts in weak months",
            "title_hi": "कमजोर महीनों में भारी छूट (डिस्काउंट) को सीमित करें",
            "impact_number": f"{cur_sym}{total_disc * 0.15:,.0f}",
            "detail_en": f"Total discounts cost {cur_sym}{total_disc:,.0f}. Trimming excessive discounts by 15% saves ~{cur_sym}{total_disc * 0.15:,.0f} without hurting core demand.",
            "detail_hi": f"कुल छूट पर {cur_sym}{total_disc:,.0f} खर्च हुए। अत्यधिक छूट में 15% कटौती करने से लगभग {cur_sym}{total_disc * 0.15:,.0f} बच सकते हैं।",
        },
        {
            "title_en": "Reduce COD returns with order confirmation & quality checks",
            "title_hi": "COD रिटर्न कम करने के लिए ऑर्डर कन्फर्मेशन और क्वालिटी चेक बढ़ाएं",
            "impact_number": f"{cur_sym}{total_ret_loss * 0.25:,.0f}",
            "detail_en": f"Returns wiped out {cur_sym}{total_ret_loss:,.0f} in sales. Cutting returns by 25% recovers ~{cur_sym}{total_ret_loss * 0.25:,.0f} in revenue.",
            "detail_hi": f"रिटर्न के कारण {cur_sym}{total_ret_loss:,.0f} की बिक्री का नुकसान हुआ। रिटर्न 25% कम करने से ~{cur_sym}{total_ret_loss * 0.25:,.0f} की कमाई वापस आ सकती है।",
        },
        {
            "title_en": "Win back At-Risk High-Value customers",
            "title_hi": "खो रहे कीमती (हाई-वैल्यू) ग्राहकों को वापस लाएं",
            "impact_number": f"{cur_sym}{at_risk_clv:,.0f}",
            "detail_en": f"{len(at_risk_hv):,} high-value customers are At Risk, representing {cur_sym}{at_risk_clv:,.0f} in lifetime value. Targeted retention offers protect this base.",
            "detail_hi": f"{len(at_risk_hv):,} कीमती ग्राहक खतरे में हैं, जिनकी कुल वैल्यू {cur_sym}{at_risk_clv:,.0f} है। इन्हें खास ऑफर देकर रोका जा सकता है।",
        },
    ]

    # Save tables
    waterfall.to_parquet(out_dir / "monthly_profit_waterfall.parquet", index=False)
    rfm_df.to_parquet(out_dir / "customer_rfm_clv.parquet", index=False)
    bleeders.to_parquet(out_dir / "loss_making_products.parquet", index=False)

    analysis_summary = {
        "total_revenue": round(float(monthly["revenue"].sum()), 2),
        "total_cost": round(float(monthly["cost"].sum()), 2),
        "total_profit": round(float(monthly["profit"].sum()), 2),
        "overall_margin_pct": round(100.0 * float(monthly["profit"].sum()) / max(1.0, float(monthly["revenue"].sum())), 2),
        "total_orders": int(monthly["orders"].sum()),
        "best_month": {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in best_month.items()},
        "worst_month": {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in worst_month.items()},
        "best_week": {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in best_week.items()},
        "worst_week": {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in worst_week.items()},
        "best_day": {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in best_day.items()},
        "worst_day": {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in worst_day.items()},
        "loss_making_products_count": int(len(bleeders)),
        "champions_summary": champ_summary,
        "recommendations": recommendations,
    }

    with (out_dir / "business_analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, indent=2, ensure_ascii=False)

    logger.info(
        "Phase 3 complete: Best month=%s (profit=%.0f), Worst month=%s (profit=%.0f), Loss-making high-vol products=%d",
        best_month["month_label"],
        best_month["profit"],
        worst_month["month_label"],
        worst_month["profit"],
        len(bleeders),
    )
    return analysis_summary


if __name__ == "__main__":
    res = run_phase3()
    print("Best Month:", res["best_month"]["month_label"], res["best_month"]["profit"])
    print("Worst Month:", res["worst_month"]["month_label"], res["worst_month"]["profit"])
    print("Loss-making high-vol products:", res["loss_making_products_count"])
