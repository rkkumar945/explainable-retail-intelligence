"""Vectorized synthetic retail dataset generator (~50k customers, ~500k orders, 12 months)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)

CATEGORIES = {
    "Electronics": [
        ("Wireless Earbuds", 1499, 950),
        ("USB-C Fast Charger", 799, 420),
        ("Smart Watch Band", 599, 250),
        ("Bluetooth Speaker", 2199, 1350),
        ("Laptop Stand", 1199, 680),
        ("HDMI Cable 2m", 399, 460),  # Intentionally thin/loss-making after discount!
    ],
    "Fashion": [
        ("Cotton Kurta", 1299, 620),
        ("Denim Jeans", 1899, 980),
        ("Running Sneakers", 2499, 1450),
        ("Casual T-Shirt", 599, 240),
        ("Winter Jacket", 3299, 1850),
        ("Silk Scarf", 899, 410),
    ],
    "Home & Kitchen": [
        ("Stainless Water Bottle", 699, 310),
        ("Non-Stick Pan", 1499, 820),
        ("LED Desk Lamp", 1099, 540),
        ("Cotton Bedsheet Set", 1699, 890),
        ("Spice Rack Organizer", 899, 430),
        ("Ceramic Coffee Mug", 349, 390),  # High-volume loss-leader
    ],
    "Beauty & Personal Care": [
        ("Vitamin C Serum", 799, 280),
        ("Herbal Shampoo", 499, 190),
        ("Sunscreen SPF 50", 599, 220),
        ("Beard Grooming Kit", 1199, 560),
        ("Moisturizing Cream", 449, 175),
    ],
    "Groceries & Essentials": [
        ("Organic Honey 500g", 450, 260),
        ("Green Tea Box", 320, 165),
        ("Cold-Pressed Olive Oil", 899, 580),
        ("Almonds 500g", 650, 440),
        ("Instant Coffee Jar", 399, 210),
    ],
    "Sports & Fitness": [
        ("Yoga Mat 6mm", 999, 480),
        ("Resistance Bands Set", 699, 290),
        ("Skipping Rope", 299, 120),
        ("Gym Duffel Bag", 1399, 760),
        ("Protein Shaker", 399, 160),
    ],
}

REGIONS = ["North", "South", "West", "East", "Central"]
REGION_WEIGHTS = [0.30, 0.25, 0.22, 0.13, 0.10]
PAYMENT_METHODS = ["UPI", "Card", "COD", "NetBanking"]
PAYMENT_WEIGHTS = [0.46, 0.28, 0.18, 0.08]


def generate_synthetic_retail_data(
    n_customers: int = 50_000,
    n_orders: int = 500_000,
    n_months: int = 12,
    start_date: str = "2025-01-01",
    seed: int = 42,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate realistic 12-month retail order data with seasonality, discounts, returns, and churn.

    Includes a realistic loss month (e.g., month 3 / March clearance with heavy discounting
    and elevated COD returns) and a strong festive peak (Oct-Nov) so root-cause analysis
    and churn models have rich, realistic patterns to discover.
    """
    rng = np.random.default_rng(seed)
    logger.info(
        "Generating synthetic retail dataset: %d customers, %d orders, %d months",
        n_customers,
        n_orders,
        n_months,
    )

    # 1. Build product catalog
    prod_rows = []
    pid = 1001
    for cat, items in CATEGORIES.items():
        for name, price, cost in items:
            prod_rows.append(
                {
                    "product_id": f"P{pid}",
                    "product_name": name,
                    "category": cat,
                    "base_price": float(price),
                    "base_cost": float(cost),
                }
            )
            pid += 1
    catalog = pd.DataFrame(prod_rows)
    n_prods = len(catalog)

    # Weight products so loss-leaders (HDMI Cable, Ceramic Mug) sell in high volume
    prod_weights = np.ones(n_prods, dtype=np.float64)
    for idx, row in catalog.iterrows():
        if row["product_name"] in ("HDMI Cable 2m", "Ceramic Coffee Mug", "Wireless Earbuds", "Cotton Kurta"):
            prod_weights[idx] = 2.6
    prod_weights /= prod_weights.sum()

    # 2. Build customer profiles with realistic tenure, region, segment, and churn propensity
    cust_ids = np.array([f"C{100000 + i}" for i in range(n_customers)])
    cust_regions = rng.choice(REGIONS, size=n_customers, p=REGION_WEIGHTS)
    cust_pref_pay = rng.choice(PAYMENT_METHODS, size=n_customers, p=PAYMENT_WEIGHTS)

    # Customer latent activity & churn-cutoff behavior:
    # 25% VIP / frequent buyers, 50% regular, 25% at-risk / early churners
    cust_tier = rng.choice([0, 1, 2], size=n_customers, p=[0.25, 0.50, 0.25])
    # Assign each customer an active window end (in days from start_date)
    total_days = n_months * 30 + 5
    start_ts = pd.Timestamp(start_date)

    # Churners stop ordering before day ~300 so the 60-day forward window has true positives
    cust_end_day = np.where(
        cust_tier == 2,
        rng.integers(60, max(90, total_days - 65), size=n_customers),
        np.where(
            cust_tier == 1,
            rng.integers(200, total_days, size=n_customers),
            total_days,
        ),
    )
    cust_start_day = np.where(
        cust_tier == 0,
        rng.integers(0, 60, size=n_customers),
        rng.integers(0, max(30, total_days // 2), size=n_customers),
    )
    cust_end_day = np.maximum(cust_end_day, cust_start_day + 15)

    # Activity weights for sampling orders
    cust_weights = np.where(cust_tier == 0, 3.0, np.where(cust_tier == 1, 1.2, 0.6))
    cust_weights /= cust_weights.sum()

    # 3. Sample customers for n_orders
    chosen_cust_idx = rng.choice(n_customers, size=n_orders, p=cust_weights)

    # Sample order day within each customer's active window + seasonal modulation
    # Rejection-free seasonal shaping: draw uniform in [start, end], then shift a fraction to Oct-Nov
    raw_days = rng.integers(
        cust_start_day[chosen_cust_idx],
        cust_end_day[chosen_cust_idx] + 1,
        size=n_orders,
    )

    # Inject festive peak (days 275..330 -> Oct-Nov) for active customers
    festive_mask = (rng.random(n_orders) < 0.18) & (cust_end_day[chosen_cust_idx] > 300) & (cust_start_day[chosen_cust_idx] < 275)
    raw_days = np.where(festive_mask, rng.integers(275, 330, size=n_orders), raw_days)
    raw_days = np.clip(raw_days, 0, total_days - 1)

    order_dates = start_ts + pd.to_timedelta(raw_days, unit="D")
    order_months = order_dates.month.to_numpy()

    # 4. Sample products, quantities, discounts, and returns
    chosen_prod_idx = rng.choice(n_prods, size=n_orders, p=prod_weights)
    unit_prices = catalog["base_price"].to_numpy()[chosen_prod_idx].astype(np.float32)
    cost_prices = catalog["base_cost"].to_numpy()[chosen_prod_idx].astype(np.float32)

    # Slight price noise (+/- 5%)
    unit_prices = np.round(unit_prices * rng.uniform(0.95, 1.05, size=n_orders), 2).astype(np.float32)

    # Quantity: mostly 1-3, occasionally 4-6
    quantities = rng.choice([1, 2, 3, 4, 5], size=n_orders, p=[0.62, 0.22, 0.10, 0.04, 0.02]).astype(np.int32)

    # Discounts: Month 3 (March) has heavy clearance discounting (avg ~28%), Oct/Nov moderate (12%)
    base_disc = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=n_orders, p=[0.45, 0.20, 0.18, 0.10, 0.07])
    march_mask = order_months == 3
    festive_month_mask = np.isin(order_months, [10, 11])
    discounts = np.where(
        march_mask,
        rng.uniform(0.22, 0.40, size=n_orders),
        np.where(festive_month_mask, rng.uniform(0.05, 0.15, size=n_orders), base_disc),
    )
    discounts = np.round(discounts, 2).astype(np.float32)

    # Payment method & region
    regions = cust_regions[chosen_cust_idx]
    payment_methods = cust_pref_pay[chosen_cust_idx]
    # Small variation in payment method
    alt_pay_mask = rng.random(n_orders) < 0.15
    payment_methods = np.where(
        alt_pay_mask,
        rng.choice(PAYMENT_METHODS, size=n_orders, p=PAYMENT_WEIGHTS),
        payment_methods,
    )

    # Return flag: higher for COD, Fashion, and Month 3 (March); higher for tier 2 churners
    return_prob = np.full(n_orders, 0.05, dtype=np.float32)
    return_prob += np.where(payment_methods == "COD", 0.06, 0.0)
    return_prob += np.where(march_mask, 0.12, 0.0)
    return_prob += np.where(cust_tier[chosen_cust_idx] == 2, 0.08, 0.0)
    return_flags = (rng.random(n_orders) < return_prob).astype(np.int8)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD{1000000 + i}" for i in range(n_orders)],
            "order_date": order_dates,
            "customer_id": cust_ids[chosen_cust_idx],
            "product_id": catalog["product_id"].to_numpy()[chosen_prod_idx],
            "product_name": catalog["product_name"].to_numpy()[chosen_prod_idx],
            "category": catalog["category"].to_numpy()[chosen_prod_idx],
            "quantity": quantities,
            "unit_price": unit_prices,
            "discount": discounts,
            "cost_price": cost_prices,
            "region": regions,
            "payment_method": payment_methods,
            "return_flag": return_flags,
        }
    )

    # 5. Inject realistic small data quality issues (~0.4% total) for Phase 2 cleaning to catch & log
    n_missing_cust = max(10, int(0.002 * n_orders))
    missing_idx = rng.choice(n_orders, size=n_missing_cust, replace=False)
    df.loc[missing_idx, "customer_id"] = None

    n_neg_qty = max(5, int(0.0005 * n_orders))
    neg_idx = rng.choice(n_orders, size=n_neg_qty, replace=False)
    df.loc[neg_idx, "quantity"] = -1

    n_dups = max(10, int(0.001 * n_orders))
    dup_rows = df.sample(n=n_dups, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Sort by order_date for realism
    df = df.sort_values("order_date").reset_index(drop=True)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".parquet":
            df.to_parquet(out, index=False)
        else:
            df.to_csv(out, index=False)
        logger.info("Saved synthetic dataset (%d rows) to %s", len(df), out)

    return df


if __name__ == "__main__":
    cfg = load_config()
    syn = cfg["synthetic"]
    generate_synthetic_retail_data(
        n_customers=syn["n_customers"],
        n_orders=syn["n_orders"],
        n_months=syn["n_months"],
        start_date=syn["start_date"],
        seed=cfg["project"]["random_seed"],
        output_path=cfg["data"]["raw_file_path"],
    )
