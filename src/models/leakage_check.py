"""Phase 4: Automated data leakage detection for churn modeling."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class LeakageError(RuntimeError):
    """Raised when automated leakage checks detect post-cutoff or target leakage."""


def run_leakage_checks(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    cutoff_date: pd.Timestamp,
    max_single_auc: float = 0.98,
    max_abs_corr: float = 0.90,
) -> Dict[str, Any]:
    """Run 3 automated leakage checks: date overlap, single-feature AUC, and feature-label correlation.

    Raises LeakageError if any check fails.
    """
    report: Dict[str, Any] = {
        "date_overlap_passed": True,
        "single_feature_auc": {},
        "feature_correlations": {},
        "suspicious_features": [],
    }

    # 1. Date overlap check: every feature_max_order_date must be strictly < cutoff_date
    if "feature_max_order_date" in df.columns:
        max_feat_dt = pd.to_datetime(df["feature_max_order_date"]).max()
        if pd.notna(max_feat_dt) and max_feat_dt >= cutoff_date:
            report["date_overlap_passed"] = False
            raise LeakageError(
                f"Date overlap leakage detected: feature_max_order_date ({max_feat_dt.date()}) >= cutoff_date ({cutoff_date.date()})"
            )

    y = df[target_col].to_numpy()
    if len(np.unique(y)) < 2:
        return report

    # 2 & 3. Single-feature AUC and Pearson correlation check on numeric features
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        vals = df[col].fillna(df[col].median()).to_numpy()
        if np.std(vals) == 0:
            continue

        corr = float(np.corrcoef(vals, y)[0, 1])
        auc_raw = float(roc_auc_score(y, vals))
        auc = max(auc_raw, 1.0 - auc_raw)

        report["feature_correlations"][col] = round(corr, 4)
        report["single_feature_auc"][col] = round(auc, 4)

        if auc > max_single_auc or abs(corr) > max_abs_corr:
            report["suspicious_features"].append(col)
            raise LeakageError(
                f"Target leakage suspected in feature '{col}': single-feature AUC={auc:.4f}, corr={corr:.4f}"
            )

    logger.info(
        "Leakage checks PASSED (0 suspicious features). Max single-feature AUC=%.4f",
        max(report["single_feature_auc"].values()) if report["single_feature_auc"] else 0.0,
    )
    return report
