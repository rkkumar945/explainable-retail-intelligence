"""Phase 9: Export Power BI-ready star schema and intelligence tables to CSV and Parquet."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import duckdb
import pandas as pd

from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)


def export_powerbi_tables(config_path: str | Path = "config.yaml") -> Dict[str, int]:
    """Export fact, dimension, churn, segment, and monthly reason tables to exports/powerbi/."""
    cfg = load_config(config_path)
    db_path = cfg["data"]["duckdb_path"]
    proc_dir = Path(cfg["data"]["processed_dir"])
    out_dir = Path(cfg["exports"]["powerbi_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(db_path, read_only=True)
    sql_tables = {
        "fact_orders": "SELECT * FROM fact_orders",
        "dim_customer": "SELECT * FROM dim_customer",
        "dim_product": "SELECT * FROM dim_product",
        "dim_date": "SELECT * FROM dim_date",
    }
    row_counts: Dict[str, int] = {}

    for name, query in sql_tables.items():
        df = con.execute(query).df()
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        row_counts[name] = int(len(df))
        logger.info("Exported %s (%d rows) to %s", name, len(df), out_dir)
    con.close()

    # Processed intelligence tables
    intel_files = {
        "churn_predictions": proc_dir / "churn_predictions.parquet",
        "customer_segments": proc_dir / "customer_rfm_clv.parquet",
        "monthly_profit_loss_reasons": proc_dir / "monthly_profit_waterfall.parquet",
    }
    for name, src_path in intel_files.items():
        df = pd.read_parquet(src_path)
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        row_counts[name] = int(len(df))
        logger.info("Exported %s (%d rows) to %s", name, len(df), out_dir)

    return row_counts


if __name__ == "__main__":
    counts = export_powerbi_tables()
    print("Power BI Exports Complete:", counts)
