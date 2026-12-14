"""Phase 7: Explainable Retail Intelligence Streamlit App (English + Hindi)."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # Add project root to sys.path for imports


import json
from pathlib import Path
from typing import Any, Dict

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.charts.chart_builder import (
    chart_monthly_profit_timeline,
    chart_profit_waterfall,
    chart_rfm_segments,
    chart_top_bottom_products,
)
from src.explain.reason_engine import ReasonEngine
from src.utils.logging_config import load_config

st.set_page_config(
    page_title="Explainable Retail Intelligence",
    page_icon="📊",
    layout="wide",
)

LABELS: Dict[str, Dict[str, str]] = {
    "en": {
        "title": "Explainable Retail Intelligence",
        "subtitle": "Simple, evidence-backed answers for your retail business",
        "nav": "Navigation",
        "lang": "Language / भाषा",
        "estimated_warn": "Note: cost_price was not in raw data; profit figures are ESTIMATED using assumed margin.",
        "pages": [
            "Overview KPIs",
            "Profit/Loss Timeline",
            "Products",
            "Customers",
            "Churn Risk",
            "Model Quality",
            "Ask the Agent",
        ],
    },
    "hi": {
        "title": "एक्सप्लेनेबल रिटेल इंटेलिजेंस",
        "subtitle": "आपके बिज़नेस के लिए आसान, डेटा-आधारित जवाब और कारण",
        "nav": "मेनू (Navigation)",
        "lang": "Language / भाषा",
        "estimated_warn": "नोट: कच्चे डेटा में cost_price नहीं था; मुनाफे के आंकड़े अनुमानित (ESTIMATED) हैं।",
        "pages": [
            "मुख्य आंकड़े (KPIs)",
            "मुनाफा/नुकसान और कारण",
            "प्रोडक्ट्स विश्लेषण",
            "ग्राहक विश्लेषण",
            "छोड़ने का जोखिम (Churn)",
            "मॉडल की गुणवत्ता",
            "एजेंट से पूछें (Ask Agent)",
        ],
    },
}


@st.cache_resource
def get_config_and_engine():
    cfg = load_config("config.yaml")
    out_dir = Path(cfg.get("paths", {}).get("processed_dir", "data/processed"))
    waterfall_file = out_dir / "monthly_profit_waterfall.parquet"
    if not waterfall_file.exists():
        with st.spinner("Running data pipeline for the first time..."):
            from src.run_pipeline import main as run_pipeline_main
            run_pipeline_main()
    engine = ReasonEngine("config.yaml")
    return cfg, engine


@st.cache_data
def load_dashboard_data(db_path: str, processed_dir: str) -> Dict[str, Any]:
    out = Path(processed_dir)
    con = duckdb.connect(db_path, read_only=True)
    products = con.execute("SELECT * FROM perf_product ORDER BY profit DESC").df()
    categories = con.execute("SELECT * FROM perf_category ORDER BY profit DESC").df()
    regions = con.execute("SELECT * FROM perf_region ORDER BY profit DESC").df()
    con.close()

    with (out / "business_analysis_summary.json").open("r", encoding="utf-8") as f:
        biz = json.load(f)
    with (out / "data_health_report.json").open("r", encoding="utf-8") as f:
        health = json.load(f)
    with (out / "churn_model_report.json").open("r", encoding="utf-8") as f:
        model_rep = json.load(f)

    return {
        "products": products,
        "categories": categories,
        "regions": regions,
        "biz": biz,
        "health": health,
        "model_rep": model_rep,
        "waterfall": pd.read_parquet(out / "monthly_profit_waterfall.parquet"),
        "rfm": pd.read_parquet(out / "customer_rfm_clv.parquet"),
        "bleeders": pd.read_parquet(out / "loss_making_products.parquet"),
        "churn_preds": pd.read_parquet(out / "churn_predictions.parquet"),
        "already_churned": pd.read_parquet(out / "already_churned_customers.parquet"),
        "shap_global": pd.read_parquet(out / "shap_global_importance.parquet"),
    }


def main() -> None:
    cfg, engine = get_config_and_engine()
    data = load_dashboard_data(cfg["data"]["duckdb_path"], cfg["data"]["processed_dir"])
    cur = cfg["data"]["currency_symbol"]

    lang_choice = st.sidebar.radio("Language / भाषा", ["English", "हिंदी (Hindi)"], horizontal=True)
    lang = "hi" if "Hindi" in lang_choice else "en"
    t = LABELS[lang]

    st.title(t["title"])
    st.caption(t["subtitle"])

    if data["health"].get("is_cost_estimated"):
        st.warning(t["estimated_warn"])

    page_idx = st.sidebar.radio(t["nav"], range(len(t["pages"])), format_func=lambda i: t["pages"][i])

    biz = data["biz"]
    waterfall = data["waterfall"]

    if page_idx == 0:  # Overview KPIs
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Revenue" if lang == "en" else "कुल बिक्री", f"{cur}{biz['total_revenue']:,.0f}")
        c2.metric("Total Profit" if lang == "en" else "कुल मुनाफा", f"{cur}{biz['total_profit']:,.0f}")
        c3.metric("Profit Margin" if lang == "en" else "मुनाफा मार्जिन", f"{biz['overall_margin_pct']:.1f}%")
        c4.metric("Total Orders" if lang == "en" else "कुल ऑर्डर", f"{biz['total_orders']:,}")

        fig, t_en, t_hi = chart_monthly_profit_timeline(waterfall, cur, lang)
        st.plotly_chart(fig, use_container_width=True)
        st.info(t_hi if lang == "hi" else t_en)

        st.subheader("Top Revenue Growth Recommendations" if lang == "en" else "कमाई बढ़ाने के मुख्य सुझाव")
        for rec in biz["recommendations"]:
            title = rec["title_hi"] if lang == "hi" else rec["title_en"]
            detail = rec["detail_hi"] if lang == "hi" else rec["detail_en"]
            st.success(f"**{title}** ({rec['impact_number']}) — {detail}")

    elif page_idx == 1:  # Profit/Loss Timeline with reasons
        fig, _, _ = chart_monthly_profit_timeline(waterfall, cur, lang)
        st.plotly_chart(fig, use_container_width=True)

        selected_month = st.selectbox(
            "Select Month to See Why Profit Changed" if lang == "en" else "कारण देखने के लिए महीना चुनें",
            waterfall["month_label"].tolist(),
        )
        row = waterfall[waterfall["month_label"] == selected_month].iloc[0]
        wfig, w_en, w_hi = chart_profit_waterfall(row, cur, lang)
        st.plotly_chart(wfig, use_container_width=True)
        st.info(w_hi if lang == "hi" else w_en)
        st.dataframe(waterfall[["month_label", "revenue", "profit", "profit_change", "reason_hi" if lang == "hi" else "reason_en"]], use_container_width=True)

    elif page_idx == 2:  # Products
        pfig, p_en, p_hi = chart_top_bottom_products(data["products"], cur, lang)
        st.plotly_chart(pfig, use_container_width=True)
        st.info(p_hi if lang == "hi" else p_en)

        st.subheader("High-Volume Products Losing Money" if lang == "en" else "ज्यादा बिकने वाले लेकिन नुकसान देने वाले प्रोडक्ट्स")
        if len(data["bleeders"]) > 0:
            st.dataframe(data["bleeders"], use_container_width=True)
        else:
            st.write("No high-volume loss-making products detected.")

        st.subheader("Category & Region Performance" if lang == "en" else "कैटेगरी और क्षेत्र के अनुसार प्रदर्शन")
        col1, col2 = st.columns(2)
        col1.dataframe(data["categories"], use_container_width=True)
        col2.dataframe(data["regions"], use_container_width=True)

    elif page_idx == 3:  # Customers
        rfig, r_en, r_hi = chart_rfm_segments(data["rfm"], cur, lang)
        st.plotly_chart(rfig, use_container_width=True)
        st.info(r_hi if lang == "hi" else r_en)

        cs = biz["champions_summary"]
        st.write(
            f"चैंपियन ग्राहक ({cs['count']:,}) कुल मुनाफे का {cs['pct_profit']}% देते हैं।"
            if lang == "hi"
            else f"Champions ({cs['count']:,} customers, {cs['pct_customers']}%) generate {cs['pct_profit']}% of total profit."
        )
        st.dataframe(data["rfm"].head(100), use_container_width=True)

    elif page_idx == 4:  # Churn Risk
        preds = data["churn_preds"]
        st.subheader("Valuable Customers About to Churn (Priority = Risk × CLV)" if lang == "en" else "छोड़ने वाले कीमती ग्राहक (प्राथमिकता = जोखिम × वैल्यू)")
        risk_filter = st.multiselect("Risk Level", ["High", "Medium", "Low"], default=["High", "Medium"])
        filtered = preds[preds["risk_level"].isin(risk_filter)]
        cols = [
            "customer_id",
            "churn_probability",
            "risk_level",
            "clv",
            "priority",
            "top_3_reasons_hi" if lang == "hi" else "top_3_reasons_en",
            "suggested_action_hi" if lang == "hi" else "suggested_action_en",
        ]
        st.dataframe(filtered[cols].head(200), use_container_width=True)

        st.subheader("Customers Who Already Churned" if lang == "en" else "जो ग्राहक पहले ही छोड़ चुके हैं")
        ch_cols = ["customer_id", "recency_days", "frequency", "clv", "reason_hi" if lang == "hi" else "reason_en"]
        st.dataframe(data["already_churned"][ch_cols].head(100), use_container_width=True)

    elif page_idx == 5:  # Model Quality
        rep = data["model_rep"]
        st.write(f"**Churn Definition:** {rep['churn_definition']} | **Best Model:** {rep['best_model']} | **Cost-Optimal Threshold:** {rep['optimal_threshold']}")
        rows = []
        for mname, mvals in rep["models"].items():
            rows.append(
                {
                    "Model": mname,
                    "Accuracy": mvals["accuracy"],
                    "Precision": mvals["precision"],
                    "Recall": mvals["recall"],
                    "F1": mvals["f1"],
                    "ROC-AUC": mvals["roc_auc"],
                    "PR-AUC": mvals["pr_auc"],
                    "Business Cost": mvals["optimal_business_cost"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        col1, col2 = st.columns(2)
        # Calibration curve
        best_cal = rep["models"][rep["best_model"]]["calibration_curve"]
        cal_fig = go.Figure()
        cal_fig.add_trace(go.Scatter(x=best_cal["mean_predicted_prob"], y=best_cal["fraction_of_positives"], mode="lines+markers", name=rep["best_model"]))
        cal_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash")))
        cal_fig.update_layout(title="Calibration Curve", xaxis_title="Predicted Probability", yaxis_title="Observed Churn Fraction")
        col1.plotly_chart(cal_fig, use_container_width=True)

        # SHAP Global Importance
        g_imp = data["shap_global"].head(10)
        shap_fig = go.Figure(go.Bar(x=g_imp["importance_pct"], y=g_imp["base_feature"], orientation="h"))
        shap_fig.update_layout(title="SHAP Global Feature Importance (%)", xaxis_title="Importance (%)", yaxis_title="Feature")
        col2.plotly_chart(shap_fig, use_container_width=True)

        st.subheader("Multi-Cutoff Backtest Stability")
        st.dataframe(pd.DataFrame(rep["backtest_stability"]), use_container_width=True)

    elif page_idx == 6:  # Ask the Agent (Text + Voice)
        st.subheader("Ask a Business Question (English or Hindi)" if lang == "en" else "अपना सवाल पूछें (अंग्रेजी या हिंदी में)")
        quick_topics = [
            "What is our total profit and loss?",
            "Why was the worst month low?",
            "Why was the best month so good?",
            "Who will churn next?",
            "Who already churned?",
            "Which are our best and worst products?",
            "Who are our most valuable customers?",
            "How can we increase revenue?",
        ]
        chosen_quick = st.selectbox("Quick Questions" if lang == "en" else "त्वरित सवाल", [""] + quick_topics)
        user_q = st.text_input("Or type your question (e.g., Why will customer C100001 churn?)" if lang == "en" else "या अपना सवाल लिखें", value=chosen_quick)

        # Optional Voice Input / Output integration (Phase 8)
        audio_bytes = None
        if hasattr(st, "audio_input"):
            audio_val = st.audio_input("Speak your question (Hindi / English)" if lang == "en" else "बोलकर सवाल पूछें (हिंदी / अंग्रेजी)")
            if audio_val is not None:
                audio_bytes = audio_val.read()

        if audio_bytes:
            try:
                from src.voice.voice_agent import transcribe_audio_bytes

                spoken_text = transcribe_audio_bytes(audio_bytes)
                if spoken_text:
                    user_q = spoken_text
                    st.success(f"Heard: {spoken_text}")
            except Exception as exc:
                st.warning(f"Voice transcription unavailable ({exc}); please use text input.")

        if user_q.strip():
            res = engine.answer(user_q, lang=lang)
            ans_text = res["answer_hi"] if lang == "hi" else res["answer_en"]
            reason_text = res["reasoning_hi"] if lang == "hi" else res["reasoning_en"]
            st.success(f"**Answer:** {ans_text}")
            st.info(f"**Why:** {reason_text}")
            st.plotly_chart(res["chart"], use_container_width=True)

            if st.button("🔊 Speak Answer" if lang == "en" else "🔊 जवाब सुनें"):
                try:
                    from src.voice.voice_agent import synthesize_speech

                    spoken_full = f"{ans_text} {reason_text}"
                    audio_path = synthesize_speech(spoken_full, lang=lang)
                    if audio_path and Path(audio_path).exists():
                        st.audio(str(audio_path))
                except Exception as exc:
                    st.warning(f"Audio playback unavailable: {exc}")


if __name__ == "__main__":
    main()
