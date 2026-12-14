"""Tests for Phase 5: SHAP Global & Local Explanations, Priority Ordering, and Already-Churned List."""
import pandas as pd

from src.explain.shap_explainer import run_phase5


def test_phase5_shap_and_priority_outputs():
    summary = run_phase5("config.yaml")
    assert summary["active_customers_scored"] > 0
    assert summary["already_churned_count"] > 0

    preds = pd.read_parquet("data/processed/churn_predictions.parquet")
    required_cols = {
        "customer_id",
        "churn_probability",
        "risk_level",
        "top_3_reasons_en",
        "top_3_reasons_hi",
        "clv",
        "suggested_action_en",
        "suggested_action_hi",
        "priority",
    }
    assert required_cols.issubset(preds.columns)
    assert preds["priority"].is_monotonic_decreasing
    assert preds["top_3_reasons_en"].str.len().min() > 5
    assert preds["top_3_reasons_hi"].str.len().min() > 5

    g_imp = pd.read_parquet("data/processed/shap_global_importance.parquet")
    assert len(g_imp) >= 5
    assert abs(g_imp["importance_pct"].sum() - 100.0) < 0.5
