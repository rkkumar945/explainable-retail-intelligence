"""Execute Phase 2: Data cleaning, health reporting, and DuckDB star schema + SQL KPIs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import duckdb

from src.cleaning.data_quality import clean_and_audit_orders
from src.ingest.loader import run_phase1
from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)


def build_duckdb_warehouse(
    clean_parquet_path: str | Path,
    duckdb_path: str | Path,
    sql_dir: str | Path = "sql",
) -> Dict[str, int]:
    """Load clean_orders.parquet into DuckDB and run all SQL scripts in order."""
    pq_path = Path(clean_parquet_path)
    db_path = Path(duckdb_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    sql_folder = Path(sql_dir)

    con = duckdb.connect(str(db_path))
    con.execute("SET threads TO 4;")
    con.execute(
        f"CREATE OR REPLACE VIEW clean_orders_source AS SELECT * FROM read_parquet('{pq_path.as_posix()}');"
    )

    sql_files = sorted(sql_folder.glob("*.sql"))
    for sql_file in sql_files:
        logger.info("Executing SQL script: %s", sql_file.name)
        query = sql_file.read_text(encoding="utf-8")
        con.execute(query)

    tables = [
        "fact_orders",
        "dim_product",
        "dim_customer",
        "dim_date",
        "kpi_daily",
        "kpi_weekly",
        "kpi_monthly",
        "perf_product",
        "perf_category",
        "perf_region",
        "customer_summary",
    ]
    counts: Dict[str, int] = {}
    for tbl in tables:
        cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts[tbl] = int(cnt)
    con.close()
    logger.info("DuckDB warehouse built at %s | Table counts: %s", db_path, counts)
    return counts


def run_phase2(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Run Phase 1 + Phase 2 end-to-end."""
    cfg = load_config(config_path)
    df_raw, load_report = run_phase1(config_path)
    df_clean, health_report = clean_and_audit_orders(
        df_raw,
        is_cost_estimated=load_report["is_cost_estimated"],
        output_dir=cfg["data"]["processed_dir"],
    )
    clean_pq = Path(cfg["data"]["processed_dir"]) / "clean_orders.parquet"
    table_counts = build_duckdb_warehouse(
        clean_parquet_path=clean_pq,
        duckdb_path=cfg["data"]["duckdb_path"],
        sql_dir="sql",
    )
    return {
        "load_report": load_report,
        "health_report": health_report,
        "table_counts": table_counts,
    }


if __name__ == "__main__":
    summary = run_phase2()
    print("Phase 2 Summary:", summary["table_counts"])
