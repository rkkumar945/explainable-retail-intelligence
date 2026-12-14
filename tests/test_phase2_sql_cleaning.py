"""Tests for Phase 2: Data Quality, Financial Reconciliation, and DuckDB Star Schema."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from src.cleaning.data_quality import clean_and_audit_orders
from src.cleaning.sql_runner import build_duckdb_warehouse


def test_clean_and_audit_orders_fixes_anomalies(tmp_path):
    raw = pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4"],
            "order_date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"]),
            "customer_id": ["C1", "C1", None, "C2", "C3"],
            "product_id": ["P1", "P1", "P2", "P1", "P2"],
            "product_name": ["A", "A", "B", "A", "B"],
            "category": ["Cat1", "Cat1", "Cat2", "Cat1", "Cat2"],
            "quantity": [2, 2, 1, -3, 1],
            "unit_price": [100.0, 100.0, 50.0, 100.0, 200.0],
            "discount": [0.10, 0.10, 0.0, 0.0, 0.0],
            "cost_price": [60.0, 60.0, 30.0, 60.0, 120.0],
            "region": ["North", "North", "South", "North", "East"],
            "payment_method": ["UPI", "UPI", "COD", "Card", "UPI"],
            "return_flag": [0, 0, 0, 0, 1],
        }
    )
    df_clean, report = clean_and_audit_orders(raw, is_cost_estimated=False, output_dir=tmp_path)
    # O2 dropped (missing customer), O1 dup dropped, O3 dropped (qty <= 0) -> 2 rows left (O1, O4)
    assert len(df_clean) == 2
    assert report["duplicates_removed"] == 1
    assert report["negative_quantity_removed"] == 1
    # O1: gross=200, disc=20, rev=180, cost=120, profit=60
    # O4 (returned): rev=0, cost=0.2*120=24, profit=-24
    assert pytest.approx(report["total_revenue"], abs=1e-2) == 180.0
    assert pytest.approx(report["total_profit"], abs=1e-2) == 36.0


def test_star_schema_and_reconciliation(tmp_path):
    raw = pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3"],
            "order_date": pd.to_datetime(["2025-01-05", "2025-01-12", "2025-02-02"]),
            "customer_id": ["C1", "C1", "C2"],
            "product_id": ["P1", "P2", "P1"],
            "product_name": ["Item1", "Item2", "Item1"],
            "category": ["CatA", "CatB", "CatA"],
            "quantity": [2, 1, 3],
            "unit_price": [100.0, 200.0, 100.0],
            "discount": [0.0, 0.1, 0.0],
            "cost_price": [50.0, 100.0, 50.0],
            "region": ["North", "North", "South"],
            "payment_method": ["UPI", "Card", "COD"],
            "return_flag": [0, 0, 0],
        }
    )
    df_clean, _ = clean_and_audit_orders(raw, output_dir=tmp_path)
    db_path = tmp_path / "test.duckdb"
    counts = build_duckdb_warehouse(tmp_path / "clean_orders.parquet", db_path, sql_dir="sql")

    assert counts["fact_orders"] == 3
    assert counts["dim_customer"] == 2
    assert counts["dim_product"] == 2
    assert counts["dim_date"] == 3

    con = duckdb.connect(str(db_path), read_only=True)
    fact_rev = con.execute("SELECT SUM(revenue) FROM fact_orders").fetchone()[0]
    monthly_rev = con.execute("SELECT SUM(revenue) FROM kpi_monthly").fetchone()[0]
    cust_rev = con.execute("SELECT SUM(monetary) FROM customer_summary").fetchone()[0]
    c1_gap = con.execute("SELECT avg_days_between_orders FROM customer_summary WHERE customer_id='C1'").fetchone()[0]
    con.close()

    assert pytest.approx(fact_rev, abs=1e-2) == monthly_rev
    assert pytest.approx(fact_rev, abs=1e-2) == cust_rev
    assert c1_gap == 7.0
