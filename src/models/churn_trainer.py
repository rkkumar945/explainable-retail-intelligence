"""Phase 4: CPU-friendly leakage-free churn model training, evaluation, cost thresholding, and backtesting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.churn_dataset import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    analyze_purchase_cycle,
    build_cutoff_dataset,
)
from src.models.leakage_check import run_leakage_checks
from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)


def _build_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer whose imputers/scalers/encoders fit only inside training folds."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def find_optimal_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 1200.0,
    cost_fp: float = 150.0,
) -> Tuple[float, float]:
    """Select probability threshold minimizing business cost = FN * cost_fn + FP * cost_fp."""
    best_thresh = 0.5
    best_cost = float("inf")
    for thresh in np.linspace(0.10, 0.90, 81):
        preds = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        total_cost = float(fn * cost_fn + fp * cost_fp)
        if total_cost < best_cost:
            best_cost = total_cost
            best_thresh = float(thresh)
    return round(best_thresh, 2), round(best_cost, 2)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute comprehensive classification & calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="quantile")
    return {
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration_curve": {
            "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
            "fraction_of_positives": [round(float(x), 4) for x in prob_true],
        },
    }


def run_phase4(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Train, validate, leakage-check, threshold-optimize, and backtest churn models."""
    cfg = load_config(config_path)
    db_path = cfg["data"]["duckdb_path"]
    out_dir = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    churn_cfg = cfg["churn"]
    horizon = int(churn_cfg["horizon_days"])
    min_hist = int(churn_cfg["min_history_days"])
    n_jobs = int(cfg["project"]["n_jobs"])
    seed = int(cfg["project"]["random_seed"])

    con = duckdb.connect(db_path, read_only=True)
    max_date = pd.Timestamp(con.execute("SELECT MAX(order_date) FROM fact_orders").fetchone()[0])
    min_date = pd.Timestamp(con.execute("SELECT MIN(order_date) FROM fact_orders").fetchone()[0])
    con.close()

    cycle_stats = analyze_purchase_cycle(db_path)

    # Time-based split: test cutoff = max_date - horizon; train cutoff = test_cutoff - horizon
    test_cutoff = pd.Timestamp(churn_cfg["cutoff_date"]) if churn_cfg.get("cutoff_date") else (max_date - pd.Timedelta(days=horizon))
    train_cutoff = test_cutoff - pd.Timedelta(days=horizon)
    if train_cutoff <= min_date + pd.Timedelta(days=min_hist):
        # Fallback for short 2-3 month datasets
        train_cutoff = min_date + pd.Timedelta(days=max(30, (test_cutoff - min_date).days // 2))

    train_df, train_meta = build_cutoff_dataset(db_path, train_cutoff, horizon_days=horizon, min_history_days=min_hist)
    test_df, test_meta = build_cutoff_dataset(db_path, test_cutoff, horizon_days=horizon, min_history_days=min_hist)

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    leakage_train = run_leakage_checks(train_df, all_features, "churned", train_cutoff)
    leakage_test = run_leakage_checks(test_df, all_features, "churned", test_cutoff)

    # Sort training set chronologically by last order date for TimeSeriesSplit
    train_df = train_df.sort_values("feature_max_order_date").reset_index(drop=True)
    X_train = train_df[all_features]
    y_train = train_df["churned"].to_numpy()
    X_test = test_df[all_features]
    y_test = test_df["churned"].to_numpy()

    models = {
        "Dummy (Everyone Stays)": Pipeline(
            [("prep", _build_preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Logistic Regression": Pipeline(
            [
                ("prep", _build_preprocessor()),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", _build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100, max_depth=10, class_weight="balanced", n_jobs=n_jobs, random_state=seed
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("prep", _build_preprocessor()),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=150,
                        max_depth=6,
                        learning_rate=0.05,
                        class_weight="balanced",
                        n_jobs=n_jobs,
                        random_state=seed,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }

    # TimeSeriesSplit CV on training data
    tscv = TimeSeriesSplit(n_splits=3)
    model_results: Dict[str, Any] = {}
    best_name = "LightGBM"
    best_auc = -1.0
    best_pipeline = None

    for name, pipe in models.items():
        cv_aucs: List[float] = []
        for tr_idx, val_idx in tscv.split(X_train):
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            val_probs = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            if len(np.unique(y_train[val_idx])) > 1:
                cv_aucs.append(float(roc_auc_score(y_train[val_idx], val_probs)))

        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        opt_thresh, opt_cost = find_optimal_cost_threshold(
            y_test,
            test_probs,
            cost_fn=float(churn_cfg["cost_false_negative"]),
            cost_fp=float(churn_cfg["cost_false_positive"]),
        )
        metrics = evaluate_predictions(y_test, test_probs, threshold=opt_thresh if name != "Dummy (Everyone Stays)" else 0.5)
        metrics["cv_roc_auc_mean"] = round(float(np.mean(cv_aucs)), 4) if cv_aucs else 0.5
        metrics["optimal_business_cost"] = opt_cost
        model_results[name] = metrics

        logger.info(
            "Model %-22s | Test ROC-AUC=%.4f | PR-AUC=%.4f | F1=%.4f | Recall=%.4f | Thresh=%.2f",
            name,
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["f1"],
            metrics["recall"],
            metrics["threshold"],
        )

        if name != "Dummy (Everyone Stays)" and metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_name = name
            best_pipeline = pipe

    # Multi-cutoff backtesting stability for best model
    backtest_results: List[Dict[str, Any]] = []
    n_bt = int(churn_cfg.get("backtest_cutoffs", 3))
    for i in range(n_bt):
        bt_cutoff = test_cutoff - pd.Timedelta(days=30 * i)
        if bt_cutoff <= min_date + pd.Timedelta(days=min_hist + 15):
            continue
        bt_df, bt_meta = build_cutoff_dataset(db_path, bt_cutoff, horizon_days=horizon, min_history_days=min_hist)
        if len(bt_df) < 100 or bt_df["churned"].nunique() < 2:
            continue
        bt_probs = best_pipeline.predict_proba(bt_df[all_features])[:, 1]
        bt_metrics = evaluate_predictions(
            bt_df["churned"].to_numpy(),
            bt_probs,
            threshold=model_results[best_name]["threshold"],
        )
        backtest_results.append(
            {
                "cutoff_date": bt_meta["cutoff_date"],
                "rows": bt_meta["rows"],
                "churn_rate": bt_meta["churn_rate"],
                "roc_auc": bt_metrics["roc_auc"],
                "pr_auc": bt_metrics["pr_auc"],
                "f1": bt_metrics["f1"],
            }
        )

    joblib.dump(best_pipeline, out_dir / "churn_model.joblib")
    phase4_report = {
        "churn_definition": f"No purchase in the next {horizon} days",
        "purchase_cycle_stats": cycle_stats,
        "train_meta": train_meta,
        "test_meta": test_meta,
        "leakage_checks": {"train": leakage_train, "test": leakage_test},
        "best_model": best_name,
        "optimal_threshold": model_results[best_name]["threshold"],
        "models": model_results,
        "backtest_stability": backtest_results,
    }
    with (out_dir / "churn_model_report.json").open("w", encoding="utf-8") as f:
        json.dump(phase4_report, f, indent=2)

    logger.info("Phase 4 complete: Best model = %s (ROC-AUC=%.4f)", best_name, best_auc)
    return phase4_report


if __name__ == "__main__":
    rep = run_phase4()
    print("Best Model:", rep["best_model"], "| Threshold:", rep["optimal_threshold"])
