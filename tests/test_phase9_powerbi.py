"""Tests for Phase 9: Power BI CSV & Parquet exports."""
from pathlib import Path

from src.exports.powerbi_exporter import export_powerbi_tables


def test_powerbi_exports_exist_and_non_empty():
    counts = export_powerbi_tables("config.yaml")
    expected_tables = [
        "fact_orders",
        "dim_customer",
        "dim_product",
        "dim_date",
        "churn_predictions",
        "customer_segments",
        "monthly_profit_loss_reasons",
    ]
    out_dir = Path("exports/powerbi")
    for tbl in expected_tables:
        assert counts[tbl] > 0
        assert (out_dir / f"{tbl}.csv").exists()
        assert (out_dir / f"{tbl}.parquet").exists()
