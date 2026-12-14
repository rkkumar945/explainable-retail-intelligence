"""Memory-safe data loader for CSV, Excel, Parquet, and Online Retail II datasets."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)

EXPECTED_COLUMNS: List[str] = [
    "order_id",
    "order_date",
    "customer_id",
    "product_id",
    "product_name",
    "category",
    "quantity",
    "unit_price",
    "discount",
    "cost_price",
    "region",
    "payment_method",
    "return_flag",
]

# Synonym mapping for automatic column detection (supports custom files + Online Retail II)
COLUMN_SYNONYMS: Dict[str, List[str]] = {
    "order_id": ["order_id", "invoice", "invoiceno", "invoice_no", "orderid", "transaction_id"],
    "order_date": ["order_date", "invoicedate", "invoice_date", "date", "orderdate", "purchase_date"],
    "customer_id": ["customer_id", "customerid", "customer id", "cust_id", "client_id"],
    "product_id": ["product_id", "stockcode", "stock_code", "sku", "item_id", "productid"],
    "product_name": ["product_name", "description", "item_name", "product", "title"],
    "category": ["category", "product_category", "dept", "department", "group"],
    "quantity": ["quantity", "qty", "units", "count"],
    "unit_price": ["unit_price", "price", "unitprice", "selling_price", "rate"],
    "discount": ["discount", "discount_pct", "disc", "discount_rate"],
    "cost_price": ["cost_price", "cost", "unit_cost", "cogs", "buying_price"],
    "region": ["region", "country", "state", "territory", "market", "zone"],
    "payment_method": ["payment_method", "payment", "pay_mode", "payment_type"],
    "return_flag": ["return_flag", "is_returned", "returned", "return", "cancelled"],
}


def auto_map_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Automatically map raw DataFrame columns to the canonical retail schema."""
    normalized_raw = {col.strip().lower().replace(" ", "_"): col for col in df.columns}
    # Also map exact lowercase without underscore normalization
    lower_raw = {col.strip().lower(): col for col in df.columns}

    rename_map: Dict[str, str] = {}
    used_raw = set()
    for target, candidates in COLUMN_SYNONYMS.items():
        if target in df.columns:
            used_raw.add(target)
            continue
        for cand in candidates:
            cand_norm = cand.lower().replace(" ", "_")
            if cand in lower_raw and lower_raw[cand] not in used_raw:
                rename_map[lower_raw[cand]] = target
                used_raw.add(lower_raw[cand])
                break
            if cand_norm in normalized_raw and normalized_raw[cand_norm] not in used_raw:
                rename_map[normalized_raw[cand_norm]] = target
                used_raw.add(normalized_raw[cand_norm])
                break

    if rename_map:
        logger.info("Auto-mapped columns: %s", rename_map)
        df = df.rename(columns=rename_map)

    return df, rename_map


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric and low-cardinality string columns to reduce RAM usage."""
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)
    for col in ["category", "region", "payment_method"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].astype("category")
    return df


def _fill_missing_optional_columns(
    df: pd.DataFrame, assumed_margin: float
) -> Tuple[pd.DataFrame, bool]:
    """Ensure required schema columns exist; estimate cost_price if missing."""
    is_cost_estimated = False

    if "category" not in df.columns:
        df["category"] = "General"
    if "discount" not in df.columns:
        df["discount"] = np.float32(0.0)
    if "region" not in df.columns:
        df["region"] = "Unknown"
    if "payment_method" not in df.columns:
        df["payment_method"] = "Unknown"
    if "return_flag" not in df.columns:
        # Infer returns from negative quantity or 'C' prefix on order_id (Online Retail II style)
        is_ret = pd.Series(False, index=df.index)
        if "quantity" in df.columns:
            is_ret = is_ret | (pd.to_numeric(df["quantity"], errors="coerce") < 0)
        if "order_id" in df.columns:
            is_ret = is_ret | df["order_id"].astype(str).str.upper().str.startswith("C")
        df["return_flag"] = is_ret.astype(np.int8)

    if "cost_price" not in df.columns or df["cost_price"].isna().all():
        is_cost_estimated = True
        unit_p = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0.0)
        df["cost_price"] = (unit_p * (1.0 - assumed_margin)).astype(np.float32)
        logger.warning(
            "cost_price column missing — using assumed_margin=%.0f%%. All profit figures will be marked as ESTIMATED.",
            assumed_margin * 100,
        )

    return df, is_cost_estimated


def load_retail_data(
    file_path: str | Path,
    months_to_load: int = 12,
    assumed_margin: float = 0.30,
    chunk_size: int = 100_000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load CSV, Excel, or Parquet retail data safely into memory.

    Returns (dataframe, load_report_dict).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input data file not found: {path.resolve()}")

    if not (1 <= months_to_load <= 12):
        raise ValueError(f"months_to_load must be between 1 and 12, got {months_to_load}")

    file_size_mb = os.path.getsize(path) / (1024 * 1024)
    ext = path.suffix.lower()
    logger.info("Loading %s (%.2f MB), months_to_load=%d", path.name, file_size_mb, months_to_load)

    if ext == ".parquet":
        # Use DuckDB to read Parquet efficiently
        con = duckdb.connect()
        df = con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
        con.close()
    elif ext == ".csv":
        chunks = []
        for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=True):
            chunk, _ = auto_map_columns(chunk)
            chunk = downcast_dataframe(chunk)
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file extension: {ext}. Use .csv, .xlsx, or .parquet")

    df, rename_map = auto_map_columns(df)
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    # Filter to requested 1..12 months window (from max date backward)
    max_date = df["order_date"].max()
    if pd.notna(max_date) and months_to_load < 12:
        cutoff = max_date - pd.DateOffset(months=months_to_load)
        before_rows = len(df)
        df = df[df["order_date"] >= cutoff].copy()
        logger.info(
            "Filtered to last %d month(s) (>= %s): %d -> %d rows",
            months_to_load,
            cutoff.date(),
            before_rows,
            len(df),
        )

    df, is_cost_estimated = _fill_missing_optional_columns(df, assumed_margin=assumed_margin)
    df = downcast_dataframe(df)

    ram_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    # Peak RAM during groupby/feature engineering is ~2.5x DataFrame size
    expected_peak_ram_mb = ram_mb * 2.5

    report: Dict[str, Any] = {
        "file_path": str(path),
        "file_size_mb": round(file_size_mb, 2),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "mapped_columns": rename_map,
        "months_loaded": months_to_load,
        "is_cost_estimated": is_cost_estimated,
        "assumed_margin": assumed_margin if is_cost_estimated else None,
        "dataframe_ram_mb": round(ram_mb, 2),
        "expected_peak_ram_mb": round(expected_peak_ram_mb, 2),
        "practical_limit_4gb_ram": "~1.5M rows in pandas (~3.8 GB peak) or ~5M rows via DuckDB out-of-core",
    }

    logger.info(
        "Loaded %d rows x %d cols | DF RAM: %.1f MB | Est. Peak RAM: %.1f MB | Cost Estimated: %s",
        report["rows"],
        report["columns"],
        report["dataframe_ram_mb"],
        report["expected_peak_ram_mb"],
        report["is_cost_estimated"],
    )
    return df, report


def load_online_retail_ii(
    file_path: str | Path,
    months_to_load: int = 12,
    assumed_margin: float = 0.30,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Dedicated loader for the public UCI Online Retail II dataset (CSV or Excel)."""
    df, report = load_retail_data(
        file_path=file_path,
        months_to_load=months_to_load,
        assumed_margin=assumed_margin,
    )
    # In Online Retail II, cancellations have negative quantity; convert to positive qty + return_flag=1
    if "quantity" in df.columns:
        neg_mask = df["quantity"] < 0
        if neg_mask.any():
            df.loc[neg_mask, "return_flag"] = np.int8(1)
            df.loc[neg_mask, "quantity"] = df.loc[neg_mask, "quantity"].abs()
    return df, report


def run_phase1(config_path: str | Path = "config.yaml") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute Phase 1 data generation (if needed) and loading according to config.yaml."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    raw_path = Path(data_cfg["raw_file_path"])

    if data_cfg["source_type"] == "synthetic" and not raw_path.exists():
        from src.ingest.synthetic_data import generate_synthetic_retail_data

        syn = cfg["synthetic"]
        generate_synthetic_retail_data(
            n_customers=syn["n_customers"],
            n_orders=syn["n_orders"],
            n_months=syn["n_months"],
            start_date=syn["start_date"],
            seed=cfg["project"]["random_seed"],
            output_path=raw_path,
        )

    if data_cfg["source_type"] == "online_retail_ii":
        return load_online_retail_ii(
            file_path=raw_path,
            months_to_load=data_cfg["months_to_load"],
            assumed_margin=data_cfg["assumed_margin"],
        )

    return load_retail_data(
        file_path=raw_path,
        months_to_load=data_cfg["months_to_load"],
        assumed_margin=data_cfg["assumed_margin"],
        chunk_size=data_cfg["chunk_size"],
    )


if __name__ == "__main__":
    df_loaded, info = run_phase1()
    print("Phase 1 Load Report:", info)
