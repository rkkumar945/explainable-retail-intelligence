"""Tests for Phase 3: Profit Waterfall Decomposition, RFM/CLV, Loss Products, and Charts."""
import duckdb
import pandas as pd
import pytest

from src.charts.chart_builder import (
    chart_monthly_profit_timeline,
    chart_profit_waterfall,
    chart_rfm_segments,
    chart_top_bottom_products,
)
from src.explain.business_analysis import run_phase3


def test_phase3_outputs_and_waterfall_reconciliation():
    summary = run_phase3("config.yaml")
    assert summary["total_revenue"] > 0
    assert summary["total_orders"] > 0
    assert summary["loss_making_products_count"] >= 1
    assert len(summary["recommendations"]) >= 4

    waterfall = pd.read_parquet("data/processed/monthly_profit_waterfall.parquet")
    assert len(waterfall) == 12
    for _, row in waterfall.iloc[1:].iterrows():
        comp_sum = (
            row["volume_effect"]
            + row["price_effect"]
            + row["discount_effect"]
            + row["returns_effect"]
            + row["new_vs_repeat_effect"]
            + row["region_effect"]
            + row["product_mix_effect"]
        )
        assert pytest.approx(comp_sum, abs=0.1) == row["profit_change"]
        assert len(row["reason_en"]) > 10
        assert len(row["reason_hi"]) > 10

    rfm = pd.read_parquet("data/processed/customer_rfm_clv.parquet")
    assert {"segment", "clv", "rfm_score"}.issubset(rfm.columns)
    assert (rfm["clv"] >= rfm["total_profit"]).all()

    con = duckdb.connect("data/processed/retail_intel.duckdb", read_only=True)
    prods = con.execute("SELECT * FROM perf_product").df()
    con.close()

    fig1, en1, hi1 = chart_monthly_profit_timeline(waterfall)
    fig2, en2, hi2 = chart_profit_waterfall(waterfall.iloc[2])
    fig3, en3, hi3 = chart_top_bottom_products(prods)
    fig4, en4, hi4 = chart_rfm_segments(rfm)
    for fig, en, hi in [(fig1, en1, hi1), (fig2, en2, hi2), (fig3, en3, hi3), (fig4, en4, hi4)]:
        assert fig.layout.title.text
        assert en and hi
