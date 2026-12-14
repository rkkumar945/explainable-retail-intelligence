"""Phase 5: SHAP global & per-customer explanations, priority scoring, and already-churned analysis."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

from src.features.churn_dataset import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_scoring_snapshot,
)
from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)

# Plain-language bilingual reason templates for SHAP feature contributions
FEATURE_REASON_MAP: Dict[str, Tuple[str, str]] = {
    "recency_days": ("Long gap since last purchase", "पिछली खरीदारी के बाद लंबा अंतराल"),
    "frequency": ("Low number of repeat orders", "दोबारा ऑर्डर की संख्या कम है"),
    "monetary": ("Lower total spending recently", "कुल खर्च कम रहा है"),
    "total_profit": ("Lower profit contribution", "मुनाफा योगदान कम है"),
    "avg_order_value": ("Smaller average order size", "औसत ऑर्डर मूल्य छोटा है"),
    "return_rate": ("High product return rate", "प्रोडक्ट रिटर्न की दर ज्यादा है"),
    "discount_usage": ("Heavy reliance on discounts", "सिर्फ छूट पर खरीदारी की आदत"),
    "avg_days_between_orders": ("Longer gap between orders", "ऑर्डर्स के बीच ज्यादा दिनों का अंतर"),
    "tenure_days": ("Short customer relationship", "ग्राहक का जुड़ाव अभी नया/कम है"),
    "orders_last_30d": ("No or few orders in last 30 days", "पिछले 30 दिनों में कम या कोई ऑर्डर नहीं"),
    "orders_last_60d": ("Drop in orders over last 60 days", "पिछले 60 दिनों में ऑर्डर घटे हैं"),
    "spend_trend_ratio": ("Recent spending is falling", "हाल के खर्च में गिरावट आई है"),
    "region": ("Regional buying pattern", "क्षेत्रीय खरीदारी का पैटर्न"),
    "payment_method": ("Payment mode pattern (e.g. COD)", "पेमेंट के तरीके का पैटर्न (जैसे COD)"),
}


def _map_transformed_feature_to_base(feat_name: str) -> str:
    """Map ColumnTransformer feature name (e.g. num__recency_days or cat__region_North) to base feature."""
    clean = feat_name.split("__", 1)[-1]
    for base in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        if clean == base or clean.startswith(f"{base}_"):
            return base
    return clean


def _suggest_action(risk_level: str, clv: float, top_reason_base: str) -> Tuple[str, str]:
    """Return actionable retention recommendation in English and Hindi."""
    if risk_level == "High" and clv >= 5000:
        return (
            "Personal retention call + 15% VIP voucher",
            "पर्सनल कॉल करें और 15% VIP वाउचर दें",
        )
    if top_reason_base == "return_rate":
        return (
            "Quality check + free exchange / support call",
            "क्वालिटी चेक और मुफ्त एक्सचेंज / सपोर्ट कॉल करें",
        )
    if risk_level == "High":
        return (
            "Send 10% win-back coupon + free shipping",
            "10% विन-बैक कूपन और मुफ्त डिलीवरी भेजें",
        )
    if risk_level == "Medium":
        return (
            "Send personalized product bundle reminder",
            "पसंदीदा प्रोडक्ट बंडल का रिमाइंडर भेजें",
        )
    return (
        "Keep in regular loyalty newsletter",
        "नियमित लॉयल्टी न्यूज़लेटर में शामिल रखें",
    )


def run_phase5(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Generate SHAP global importance, per-customer churn explanations, and already-churned summary."""
    cfg = load_config(config_path)
    db_path = cfg["data"]["duckdb_path"]
    out_dir = Path(cfg["data"]["processed_dir"])
    horizon = int(cfg["churn"]["horizon_days"])

    pipeline = joblib.load(out_dir / "churn_model.joblib")
    with (out_dir / "churn_model_report.json").open("r", encoding="utf-8") as f:
        model_rep = json.load(f)
    opt_thresh = float(model_rep["optimal_threshold"])

    rfm_df = pd.read_parquet(out_dir / "customer_rfm_clv.parquet")[["customer_id", "clv", "segment"]]
    active_df, already_churned_df = build_scoring_snapshot(db_path, horizon_days=horizon)
    active_df = active_df.merge(rfm_df, on="customer_id", how="left")
    active_df["clv"] = active_df["clv"].fillna(active_df["monetary"]).astype(float)
    active_df["segment"] = active_df["segment"].fillna("Regular")

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_active = active_df[all_features]

    # Predict churn probabilities
    probs = pipeline.predict_proba(X_active)[:, 1]
    active_df["churn_probability"] = np.round(probs, 4)
    active_df["risk_level"] = np.where(
        probs >= max(opt_thresh, 0.50),
        "High",
        np.where(probs >= opt_thresh, "Medium", "Low"),
    )
    active_df["priority"] = np.round(active_df["churn_probability"] * active_df["clv"], 2)

    # Sort by priority descending (valuable customers about to churn first)
    active_df = active_df.sort_values("priority", ascending=False).reset_index(drop=True)

    # Compute SHAP values efficiently on transformed matrix
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    feat_names = list(prep.get_feature_names_out())
    base_feat_map = [_map_transformed_feature_to_base(f) for f in feat_names]

    # Sample up to 1500 rows for global importance, and explain top 2000 priority customers in detail
    sample_n = min(1500, len(X_active))
    explain_n = min(2000, len(X_active))
    X_sample_trans = prep.transform(X_active.iloc[:sample_n])
    X_explain_trans = prep.transform(X_active.iloc[:explain_n])

    if hasattr(clf, "estimators_") or clf.__class__.__name__.startswith("LGBM"):
        explainer = shap.TreeExplainer(clf)
        shap_sample = explainer.shap_values(X_sample_trans, check_additivity=False)
        shap_explain = explainer.shap_values(X_explain_trans, check_additivity=False)
    else:
        explainer = shap.LinearExplainer(clf, X_sample_trans)
        shap_sample = explainer.shap_values(X_sample_trans)
        shap_explain = explainer.shap_values(X_explain_trans)

    # Handle binary list/3D array from TreeExplainer (RF returns [n, f, 2] or list of 2 arrays)
    def _extract_pos_shap(sv: Any) -> np.ndarray:
        if isinstance(sv, list):
            return np.asarray(sv[1])
        arr = np.asarray(sv)
        if arr.ndim == 3:
            return arr[:, :, 1]
        return arr

    sv_global = _extract_pos_shap(shap_sample)
    sv_local = _extract_pos_shap(shap_explain)

    # Aggregate global importance to base features
    abs_mean = np.abs(sv_global).mean(axis=0)
    global_df = (
        pd.DataFrame({"base_feature": base_feat_map, "mean_abs_shap": abs_mean})
        .groupby("base_feature", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
    )
    global_df["importance_pct"] = np.round(
        100.0 * global_df["mean_abs_shap"] / max(1e-9, global_df["mean_abs_shap"].sum()), 2
    )
    global_df.to_parquet(out_dir / "shap_global_importance.parquet", index=False)

    # Build top-3 plain-language reasons per customer (SHAP for top explain_n, rule-based fallback for rest)
    reasons_en_list: List[str] = []
    reasons_hi_list: List[str] = []
    actions_en_list: List[str] = []
    actions_hi_list: List[str] = []

    top_global_feats = global_df["base_feature"].tolist()[:3]

    for idx in range(len(active_df)):
        row = active_df.iloc[idx]
        if idx < explain_n:
            # Aggregate local SHAP by base feature
            row_sv = sv_local[idx]
            agg: Dict[str, float] = {}
            for b_feat, val in zip(base_feat_map, row_sv):
                agg[b_feat] = agg.get(b_feat, 0.0) + float(val)
            # Pick top 3 features pushing toward churn (or largest magnitude)
            sorted_feats = sorted(agg.keys(), key=lambda k: agg[k], reverse=True)[:3]
        else:
            sorted_feats = top_global_feats

        en_parts = [FEATURE_REASON_MAP.get(f, (f, f))[0] for f in sorted_feats]
        hi_parts = [FEATURE_REASON_MAP.get(f, (f, f))[1] for f in sorted_feats]
        reasons_en_list.append("; ".join(en_parts))
        reasons_hi_list.append("; ".join(hi_parts))

        act_en, act_hi = _suggest_action(row["risk_level"], float(row["clv"]), sorted_feats[0])
        actions_en_list.append(act_en)
        actions_hi_list.append(act_hi)

    active_df["top_3_reasons_en"] = reasons_en_list
    active_df["top_3_reasons_hi"] = reasons_hi_list
    active_df["suggested_action_en"] = actions_en_list
    active_df["suggested_action_hi"] = actions_hi_list
    active_df.to_parquet(out_dir / "churn_predictions.parquet", index=False)

    # Already churned customers + common reasons
    already_churned_df = already_churned_df.merge(rfm_df, on="customer_id", how="left")
    already_churned_df["clv"] = already_churned_df["clv"].fillna(already_churned_df["monetary"])

    def _churned_reason(r: pd.Series) -> Tuple[str, str]:
        if r["frequency"] == 1:
            return (
                f"One-time buyer who stopped after first order ({r['recency_days']}d ago)",
                f"केवल एक बार खरीदारी की और फिर वापस नहीं आए ({r['recency_days']} दिन पहले)",
            )
        if r["return_rate"] >= 0.20:
            return (
                f"High return rate ({r['return_rate']*100:.0f}%) before stopping",
                f"रुकने से पहले रिटर्न दर बहुत अधिक ({r['return_rate']*100:.0f}%) थी",
            )
        return (
            f"Inactive for {r['recency_days']} days (exceeded {horizon}d cycle)",
            f"{r['recency_days']} दिनों से कोई ऑर्डर नहीं ({horizon} दिन की सीमा पार)",
        )

    ch_reasons = already_churned_df.apply(_churned_reason, axis=1)
    already_churned_df["reason_en"] = [x[0] for x in ch_reasons]
    already_churned_df["reason_hi"] = [x[1] for x in ch_reasons]
    already_churned_df = already_churned_df.sort_values("clv", ascending=False).reset_index(drop=True)
    already_churned_df.to_parquet(out_dir / "already_churned_customers.parquet", index=False)

    summary = {
        "active_customers_scored": int(len(active_df)),
        "high_risk_count": int((active_df["risk_level"] == "High").sum()),
        "medium_risk_count": int((active_df["risk_level"] == "Medium").sum()),
        "already_churned_count": int(len(already_churned_df)),
        "top_global_drivers": global_df.head(5).to_dict(orient="records"),
    }
    logger.info(
        "Phase 5 complete: %d active scored (High=%d, Med=%d), %d already churned",
        summary["active_customers_scored"],
        summary["high_risk_count"],
        summary["medium_risk_count"],
        summary["already_churned_count"],
    )
    return summary


if __name__ == "__main__":
    s = run_phase5()
    print("Phase 5 Summary:", s)
