"""Tests for Phase 1: Data Input, Column Mapping, Cost Estimation, and Memory Safety."""
import pandas as pd
import pytest

from src.ingest.loader import (
    EXPECTED_COLUMNS,
    auto_map_columns,
    load_online_retail_ii,
    load_retail_data,
    run_phase1,
)
from src.ingest.synthetic_data import generate_synthetic_retail_data


def test_synthetic_generator_and_loader_parquet(tmp_path):
    out_file = tmp_path / "syn.parquet"
    df_gen = generate_synthetic_retail_data(
        n_customers=500, n_orders=5000, n_months=12, output_path=out_file
    )
    assert len(df_gen) >= 5000
    assert set(EXPECTED_COLUMNS).issubset(df_gen.columns)

    df_loaded, report = load_retail_data(out_file, months_to_load=12)
    assert report["rows"] == len(df_gen)
    assert report["is_cost_estimated"] is False
    assert report["dataframe_ram_mb"] < 50.0

    df_3m, report_3m = load_retail_data(out_file, months_to_load=3)
    assert 0 < len(df_3m) < len(df_loaded)


def test_auto_column_mapping_and_missing_cost_price(tmp_path):
    csv_path = tmp_path / "custom.csv"
    raw = pd.DataFrame(
        {
            "Invoice": ["INV1", "CINV2"],
            "InvoiceDate": ["2025-01-10", "2025-02-15"],
            "Customer ID": ["C1", "C2"],
            "StockCode": ["P1", "P2"],
            "Description": ["Widget A", "Widget B"],
            "Quantity": [2, -1],
            "Price": [100.0, 200.0],
            "Country": ["India", "India"],
        }
    )
    raw.to_csv(csv_path, index=False)

    df, report = load_online_retail_ii(csv_path, months_to_load=12, assumed_margin=0.25)
    assert report["is_cost_estimated"] is True
    assert set(EXPECTED_COLUMNS).issubset(df.columns)
    assert df.loc[df["order_id"] == "CINV2", "return_flag"].iloc[0] == 1
    assert df.loc[df["order_id"] == "CINV2", "quantity"].iloc[0] == 1
    assert pytest.approx(df.loc[df["order_id"] == "INV1", "cost_price"].iloc[0], rel=1e-3) == 75.0


def test_excel_loader(tmp_path):
    xlsx_path = tmp_path / "orders.xlsx"
    raw = pd.DataFrame(
        {
            "order_id": ["O1", "O2"],
            "order_date": ["2025-05-01", "2025-05-02"],
            "customer_id": ["C1", "C2"],
            "product_id": ["P1", "P2"],
            "product_name": ["Item 1", "Item 2"],
            "quantity": [1, 3],
            "unit_price": [500.0, 200.0],
        }
    )
    raw.to_excel(xlsx_path, index=False)
    df, report = load_retail_data(xlsx_path, months_to_load=12, assumed_margin=0.30)
    assert report["rows"] == 2
    assert report["is_cost_estimated"] is True
