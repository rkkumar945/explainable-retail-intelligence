"""Single-command end-to-end pipeline runner (Phases 1 -> 2 -> 3 -> 4 -> 5 -> 9)."""
from __future__ import annotations

from pathlib import Path

from src.cleaning.sql_runner import run_phase2
from src.explain.business_analysis import run_phase3
from src.explain.shap_explainer import run_phase5
from src.exports.powerbi_exporter import export_powerbi_tables
from src.models.churn_trainer import run_phase4
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def run_all(config_path: str | Path = "config.yaml") -> None:
    """Execute the full Explainable Retail Intelligence pipeline."""
    logger.info("=== Running Phase 1 & 2: Ingestion, Cleaning & DuckDB Star Schema ===")
    run_phase2(config_path)

    logger.info("=== Running Phase 3: Business Analysis & Profit Waterfall ===")
    run_phase3(config_path)

    logger.info("=== Running Phase 4: Leakage-Free Churn Model Training ===")
    run_phase4(config_path)

    logger.info("=== Running Phase 5: SHAP Explainability & Priority Scoring ===")
    run_phase5(config_path)

    logger.info("=== Running Phase 9: Power BI Exports ===")
    export_powerbi_tables(config_path)

    logger.info("=== Full Pipeline Complete! ===")


if __name__ == "__main__":
    run_all()
