"""Tests for Phase 10: End-to-end financial reconciliation and documentation verification."""
from pathlib import Path

import duckdb
import pandas as pd
import pytest


def test_totals_reconcile_across_raw_sql_and_powerbi():
    clean_df = pd.read_parquet("data/processed/clean_orders.parquet")
    raw_rev = float(clean_df["revenue"].sum())
    raw_prof = float(clean_df["profit"].sum())

    con = duckdb.connect("data/processed/retail_intel.duckdb", read_only=True)
    fact_rev, fact_prof = con.execute("SELECT SUM(revenue), SUM(profit) FROM fact_orders").fetchone()
    monthly_rev, monthly_prof = con.execute("SELECT SUM(revenue), SUM(profit) FROM kpi_monthly").fetchone()
    prod_rev, prod_prof = con.execute("SELECT SUM(revenue), SUM(profit) FROM perf_product").fetchone()
    reg_rev, reg_prof = con.execute("SELECT SUM(revenue), SUM(profit) FROM perf_region").fetchone()
    con.close()

    assert pytest.approx(raw_rev, rel=1e-5) == fact_rev
    assert pytest.approx(raw_rev, rel=1e-5) == monthly_rev
    assert pytest.approx(raw_rev, rel=1e-5) == prod_rev
    assert pytest.approx(raw_rev, rel=1e-5) == reg_rev

    assert pytest.approx(raw_prof, rel=1e-5) == fact_prof
    assert pytest.approx(raw_prof, rel=1e-5) == monthly_prof
    assert pytest.approx(raw_prof, rel=1e-5) == prod_prof
    assert pytest.approx(raw_prof, rel=1e-5) == reg_prof

    pbi_fact = pd.read_parquet("exports/powerbi/fact_orders.parquet")
    assert pytest.approx(raw_rev, rel=1e-5) == float(pbi_fact["revenue"].sum())


def test_required_docs_and_artifacts_exist():
    required = [
        "README.md",
        "requirements.txt",
        "config.yaml",
        "reports/trust_report.md",
        "reports/powerbi_guide.md",
        "notebooks/01_end_to_end_walkthrough.ipynb",
        "app/streamlit_app.py",
    ]
    for path_str in required:
        assert Path(path_str).exists(), f"Missing required file: {path_str}"
