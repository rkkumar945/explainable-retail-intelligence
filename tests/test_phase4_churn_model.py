"""Tests for Phase 4: Leakage-Free Churn Modeling, Automated Leakage Checks, and Backtesting."""
import pandas as pd
import pytest

from src.models.churn_trainer import run_phase4
from src.models.leakage_check import LeakageError, run_leakage_checks


def test_leakage_check_fails_on_post_cutoff_data():
    cutoff = pd.Timestamp("2025-09-01")
    df = pd.DataFrame(
        {
            "feature_max_order_date": [pd.Timestamp("2025-08-15"), pd.Timestamp("2025-09-05")],
            "recency_days": [10, 5],
            "churned": [0, 1],
        }
    )
    with pytest.raises(LeakageError, match="Date overlap leakage"):
        run_leakage_checks(df, ["recency_days"], "churned", cutoff)


def test_leakage_check_fails_on_target_leaking_feature():
    cutoff = pd.Timestamp("2025-09-01")
    df = pd.DataFrame(
        {
            "feature_max_order_date": [pd.Timestamp("2025-08-10")] * 20,
            "future_orders": [0, 1] * 10,
            "churned": [1, 0] * 10,
        }
    )
    with pytest.raises(LeakageError, match="Target leakage suspected"):
        run_leakage_checks(df, ["future_orders"], "churned", cutoff)


def test_phase4_training_and_metrics():
    rep = run_phase4("config.yaml")
    assert "models" in rep
    assert set(rep["models"].keys()) == {
        "Dummy (Everyone Stays)",
        "Logistic Regression",
        "Random Forest",
        "LightGBM",
    }
    best_name = rep["best_model"]
    assert rep["models"][best_name]["roc_auc"] > rep["models"]["Dummy (Everyone Stays)"]["roc_auc"]
    assert len(rep["backtest_stability"]) >= 2
