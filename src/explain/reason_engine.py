"""Phase 6: Offline template-driven Reason Engine returning WHAT, WHY, bilingual explanations, and charts."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import duckdb
import pandas as pd
import plotly.graph_objects as go

from src.charts.chart_builder import (
    attach_takeaway,
    chart_monthly_profit_timeline,
    chart_profit_waterfall,
    chart_rfm_segments,
    chart_top_bottom_products,
)
from src.utils.logging_config import get_logger, load_config

logger = get_logger(__name__)


class ReasonEngine:
    """Offline bilingual (English + Hindi) retail reason engine backed by DuckDB and processed artifacts."""

    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.cfg = load_config(config_path)
        self.db_path = self.cfg["data"]["duckdb_path"]
        self.out_dir = Path(self.cfg["data"]["processed_dir"])
        self.cur = self.cfg["data"]["currency_symbol"]

        with (self.out_dir / "business_analysis_summary.json").open("r", encoding="utf-8") as f:
            self.biz = json.load(f)
        with (self.out_dir / "data_health_report.json").open("r", encoding="utf-8") as f:
            self.health = json.load(f)
        self.is_estimated = bool(self.health.get("is_cost_estimated", False))

        self.waterfall = pd.read_parquet(self.out_dir / "monthly_profit_waterfall.parquet")
        self.rfm = pd.read_parquet(self.out_dir / "customer_rfm_clv.parquet")
        self.bleeders = pd.read_parquet(self.out_dir / "loss_making_products.parquet")
        self.churn_preds = pd.read_parquet(self.out_dir / "churn_predictions.parquet")
        self.already_churned = pd.read_parquet(self.out_dir / "already_churned_customers.parquet")

        con = duckdb.connect(self.db_path, read_only=True)
        self.products = con.execute("SELECT * FROM perf_product ORDER BY profit DESC").df()
        con.close()

    def detect_intent(self, query: str) -> Dict[str, Optional[str]]:
        """Map a natural-language English or Hindi/Hinglish question to a supported topic + entity."""
        q = query.lower().strip()
        cust_match = re.search(r"\b(c\d{4,8})\b", q, re.IGNORECASE)
        cust_id = cust_match.group(1).upper() if cust_match else None

        # Month extraction (e.g., "March", "Jul 2025", "2025-03", "जनवरी", "जुलाई")
        month_match = re.search(
            r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(\s+\d{4})?|\b20\d{2}-\d{2}\b",
            q,
        )
        month_hint = month_match.group(0) if month_match else None

        if cust_id or ("why" in q and "churn" in q and "customer" in q) or ("क्यों" in q and "ग्राहक" in q):
            return {"topic": "why_customer_churn", "customer_id": cust_id, "month": None}
        if "already churn" in q or "churned" in q or "छोड़ चुके" in q or "जा चुके" in q:
            return {"topic": "who_already_churned", "customer_id": None, "month": None}
        if "who will churn" in q or "churn risk" in q or "likely to churn" in q or "कौन" in q and ("छोड़" in q or "चर्न" in q):
            return {"topic": "who_will_churn", "customer_id": None, "month": None}
        if "increase revenue" in q or "grow" in q or "recommend" in q or "बढ़ा" in q or "सुझाव" in q:
            return {"topic": "increase_revenue", "customer_id": None, "month": None}
        if "valuable customer" in q or "best customer" in q or "top customer" in q or "कीमती ग्राहक" in q:
            return {"topic": "valuable_customers", "customer_id": None, "month": None}
        if "product" in q or "प्रोडक्ट" in q or "सामान" in q:
            return {"topic": "best_products", "customer_id": None, "month": None}
        if ("best" in q or "peak" in q or "highest" in q or "सबसे अच्छा" in q) and ("month" in q or "महीना" in q or month_hint):
            return {"topic": "why_month_best", "customer_id": None, "month": month_hint}
        if ("loss" in q or "worst" in q or "drop" in q or "lowest" in q or "नुकसान" in q or "कम" in q) and ("month" in q or "महीना" in q or month_hint):
            return {"topic": "why_month_loss", "customer_id": None, "month": month_hint}
        return {"topic": "total_profit_loss", "customer_id": None, "month": None}

    def _find_month_row(self, month_hint: Optional[str], default_mode: str = "worst") -> pd.Series:
        if month_hint:
            m = month_hint.lower()
            mask = self.waterfall["month_label"].str.lower().str.contains(m[:3]) | (
                self.waterfall["year_month"] == m
            )
            if mask.any():
                return self.waterfall[mask].iloc[0]
        idx = self.waterfall["profit"].idxmin() if default_mode == "worst" else self.waterfall["profit"].idxmax()
        return self.waterfall.loc[idx]

    def answer(
        self,
        topic_or_query: str,
        customer_id: Optional[str] = None,
        month_hint: Optional[str] = None,
        lang: str = "en",
    ) -> Dict[str, Any]:
        """Return answer, evidence, bilingual reasoning, and a labelled Plotly chart."""
        known_topics = {
            "total_profit_loss",
            "why_month_loss",
            "why_month_best",
            "who_will_churn",
            "why_customer_churn",
            "who_already_churned",
            "best_products",
            "valuable_customers",
            "increase_revenue",
        }
        if topic_or_query in known_topics:
            topic = topic_or_query
        else:
            intent = self.detect_intent(topic_or_query)
            topic = intent["topic"] or "total_profit_loss"
            customer_id = customer_id or intent.get("customer_id")
            month_hint = month_hint or intent.get("month")

        est_tag_en = " (estimated)" if self.is_estimated else ""
        est_tag_hi = " (अनुमानित)" if self.is_estimated else ""

        if topic == "total_profit_loss":
            rev = self.biz["total_revenue"]
            prof = self.biz["total_profit"]
            margin = self.biz["overall_margin_pct"]
            orders = self.biz["total_orders"]
            best_m = self.biz["best_month"]
            worst_m = self.biz["worst_month"]
            fig, t_en, t_hi = chart_monthly_profit_timeline(self.waterfall, self.cur, lang)
            return {
                "topic": topic,
                "answer_en": f"Total revenue is {self.cur}{rev:,.0f} across {orders:,} orders, with total profit{est_tag_en} of {self.cur}{prof:,.0f} ({margin:.1f}% margin).",
                "answer_hi": f"कुल {orders:,} ऑर्डर्स से कुल बिक्री {self.cur}{rev:,.0f} और कुल मुनाफा{est_tag_hi} {self.cur}{prof:,.0f} ({margin:.1f}% मार्जिन) रहा।",
                "evidence": {"total_revenue": rev, "total_profit": prof, "margin_pct": margin, "orders": orders},
                "reasoning_en": f"Profit peaked in {best_m['month_label']} ({self.cur}{best_m['profit']:,.0f}) and was lowest in {worst_m['month_label']} ({self.cur}{worst_m['profit']:,.0f}).",
                "reasoning_hi": f"मुनाफा सबसे ज्यादा {best_m['month_label']} ({self.cur}{best_m['profit']:,.0f}) में और सबसे कम {worst_m['month_label']} ({self.cur}{worst_m['profit']:,.0f}) में रहा।",
                "chart": fig,
                "takeaway_en": t_en,
                "takeaway_hi": t_hi,
            }

        if topic in ("why_month_loss", "why_month_best"):
            mode = "worst" if topic == "why_month_loss" else "best"
            row = self._find_month_row(month_hint, default_mode=mode)
            fig, t_en, t_hi = chart_profit_waterfall(row, self.cur, lang)
            return {
                "topic": topic,
                "answer_en": f"{row['month_label']} had revenue {self.cur}{row['revenue']:,.0f} and profit{est_tag_en} {self.cur}{row['profit']:,.0f} (change: {row['profit_change']:+,.0f}).",
                "answer_hi": f"{row['month_label']} में बिक्री {self.cur}{row['revenue']:,.0f} और मुनाफा{est_tag_hi} {self.cur}{row['profit']:,.0f} रहा (बदलाव: {row['profit_change']:+,.0f})।",
                "evidence": row.to_dict(),
                "reasoning_en": row["reason_en"],
                "reasoning_hi": row["reason_hi"],
                "chart": fig,
                "takeaway_en": t_en,
                "takeaway_hi": t_hi,
            }

        if topic == "who_will_churn":
            top10 = self.churn_preds.head(10)
            high_cnt = int((self.churn_preds["risk_level"] == "High").sum())
            at_risk_clv = float(self.churn_preds[self.churn_preds["risk_level"] == "High"]["clv"].sum())
            fig = go.Figure(
                go.Bar(
                    x=top10["customer_id"],
                    y=top10["priority"],
                    marker_color="#d32f2f",
                    text=top10["churn_probability"].apply(lambda p: f"{p*100:.0f}%"),
                )
            )
            fig.update_layout(
                title="Top 10 Priority Customers Likely to Churn" if lang == "en" else "छोड़ने की संभावना वाले शीर्ष 10 कीमती ग्राहक",
                xaxis_title="Customer ID",
                yaxis_title=f"Priority Score (Risk × CLV {self.cur})",
            )
            t_en = f"{high_cnt:,} customers are at High churn risk, representing {self.cur}{at_risk_clv:,.0f} in CLV."
            t_hi = f"{high_cnt:,} ग्राहक उच्च जोखिम में हैं, जिनकी कुल वैल्यू {self.cur}{at_risk_clv:,.0f} है।"
            fig, t_en, t_hi = attach_takeaway(fig, t_en, t_hi, lang)
            top_ids = ", ".join(top10["customer_id"].head(5).tolist())
            return {
                "topic": topic,
                "answer_en": f"{high_cnt:,} active customers are at High risk of churning. Top priority IDs: {top_ids}.",
                "answer_hi": f"{high_cnt:,} सक्रिय ग्राहकों के छोड़ने का उच्च जोखिम है। सबसे जरूरी ग्राहक: {top_ids}।",
                "evidence": {"high_risk_count": high_cnt, "at_risk_clv": round(at_risk_clv, 2), "top_5": top10.head(5)[["customer_id", "churn_probability", "clv", "top_3_reasons_en"]].to_dict(orient="records")},
                "reasoning_en": "Prioritized by churn risk × customer lifetime value so high-value buyers are saved first.",
                "reasoning_hi": "ग्राहकों को 'छोड़ने का जोखिम × कुल वैल्यू' के आधार पर चुना गया है ताकि कीमती ग्राहकों को पहले बचाया जा सके।",
                "chart": fig,
                "takeaway_en": t_en,
                "takeaway_hi": t_hi,
            }

        if topic == "why_customer_churn":
            if customer_id and customer_id in set(self.churn_preds["customer_id"]):
                row = self.churn_preds[self.churn_preds["customer_id"] == customer_id].iloc[0]
            else:
                row = self.churn_preds.iloc[0]
            cid = row["customer_id"]
            prob = float(row["churn_probability"]) * 100
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob,
                    title={"text": f"Churn Risk: {cid} (%)"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#c62828"}},
                )
            )
            fig.update_layout(title=f"Customer {cid} Churn Risk" if lang == "en" else f"ग्राहक {cid} छोड़ने का जोखिम")
            t_en = f"{cid} has {prob:.1f}% churn risk; suggested action: {row['suggested_action_en']}."
            t_hi = f"{cid} के छोड़ने की संभावना {prob:.1f}% है; सुझाव: {row['suggested_action_hi']}।"
            fig, t_en, t_hi = attach_takeaway(fig, t_en, t_hi, lang)
            return {
                "topic": topic,
                "answer_en": f"Customer {cid} has {prob:.1f}% churn risk ({row['risk_level']} Risk), CLV {self.cur}{row['clv']:,.0f}.",
                "answer_hi": f"ग्राहक {cid} के छोड़ने का जोखिम {prob:.1f}% ({row['risk_level']}) है, कुल वैल्यू {self.cur}{row['clv']:,.0f}।",
                "evidence": row[["customer_id", "churn_probability", "risk_level", "clv", "recency_days", "frequency", "return_rate"]].to_dict(),
                "reasoning_en": f"Top reasons: {row['top_3_reasons_en']}. Action: {row['suggested_action_en']}.",
                "reasoning_hi": f"मुख्य कारण: {row['top_3_reasons_hi']}। उपाय: {row['suggested_action_hi']}।",
                "chart": fig,
                "takeaway_en": t_en,
                "takeaway_hi": t_hi,
            }

        if topic == "who_already_churned":
            cnt = int(len(self.already_churned))
            lost_clv = float(self.already_churned["clv"].sum())
            top_reasons = self.already_churned["reason_en"].str.split("(").str[0].value_counts().head(4)
            fig = go.Figure(
                go.Bar(x=top_reasons.index.tolist(), y=top_reasons.values.tolist(), marker_color="#6a1b9a")
            )
            fig.update_layout(
                title="Why Customers Already Churned" if lang == "en" else "ग्राहक पहले ही क्यों जा चुके हैं",
                xaxis_title="Primary Reason",
                yaxis_title="Customer Count",
            )
            t_en = f"{cnt:,} customers have already churned ({self.cur}{lost_clv:,.0f} historical CLV)."
            t_hi = f"{cnt:,} ग्राहक पहले ही जा चुके हैं (कुल वैल्यू {self.cur}{lost_clv:,.0f})।"
            fig, t_en, t_hi = attach_takeaway(fig, t_en, t_hi, lang)
            return {
                "topic": topic,
                "answer_en": f"{cnt:,} customers have already churned (no order in >{self.cfg['churn']['horizon_days']} days).",
                "answer_hi": f"{cnt:,} ग्राहक पहले ही जा चुके हैं ({self.cfg['churn']['horizon_days']} दिनों से कोई ऑर्डर नहीं)।",
                "evidence": {"already_churned_count": cnt, "lost_clv": round(lost_clv, 2), "reason_counts": top_reasons.to_dict()},
                "reasoning_en": f"Most common pattern: {top_reasons.index[0]} ({top_reasons.iloc[0]:,} customers).",
                "reasoning_hi": f"सबसे आम कारण: एक बार खरीदकर रुक जाना या अधिक रिटर्न होना।",
                "chart": fig,
                "takeaway_en": t_en,
                "takeaway_hi": t_hi,
            }

        if topic == "best_products":
            fig, t_en, t_hi = chart_top_bottom_products(self.products, self.cur, lang)
            top_p = self.products.iloc[0]
            n_bleed = len(self.bleeders)
            bleed_names = ", ".join(self.bleeders["product_name"].head(3).tolist()) if n_bleed else "None"
            return {
                "topic": topic,
                "answer_en": f"Top product is {top_p['product_name']} ({self.cur}{top_p['profit']:,.0f} profit). {n_bleed} high-volume products are losing money: {bleed_names}.",
                "answer_hi": f"सबसे ज्यादा मुनाफा {top_p['product_name']} ({self.cur}{top_p['profit']:,.0f}) ने दिया। {n_bleed} ज्यादा बिकने वाले प्रोडक्ट नुकसान दे रहे हैं: {bleed_names}।",
                "evidence": {"top_product": top_p.to_dict(), "loss_making_products": self.bleeders[["product_name", "units_sold", "profit"]].to_dict(orient="records")},
                "reasoning_en": f"High-volume loss-makers sell many units but have negative margins after discounts and returns.",
                "reasoning_hi": f"नुकसान देने वाले प्रोडक्ट बड़ी मात्रा में बिकते हैं लेकिन छूट और रिटर्न के बाद घाटे में रहते हैं।",
                "chart": fig,
                "takeaway_en": t_en,
                "takeaway_hi": t_hi,
            }

        if topic == "valuable_customers":
            fig, t_en, t_hi = chart_rfm_segments(self.rfm, self.cur, lang)
            cs = self.biz["champions_summary"]
            return {
                "topic": topic,
                "answer_en": f"Champions are {cs['pct_customers']}% of customers ({cs['count']:,}) but generate {cs['pct_profit']}% of total profit.",
                "answer_hi": f"चैंपियन ग्राहक कुल ग्राहकों का {cs['pct_customers']}% ({cs['count']:,}) हैं लेकिन कुल मुनाफे का {cs['pct_profit']}% देते हैं।",
                "evidence": cs,
                "reasoning_en": f"They order {cs['avg_frequency']}x vs {cs['other_avg_frequency']}x for others, spend {self.cur}{cs['avg_aov']:,.0f} per order, and return fewer items ({cs['avg_return_rate']}% vs {cs['other_return_rate']}%).",
                "reasoning_hi": f"वे औसतन {cs['avg_frequency']} बार ऑर्डर करते हैं (बाकी {cs['other_avg_frequency']} बार), प्रति ऑर्डर {self.cur}{cs['avg_aov']:,.0f} खर्च करते हैं, और कम रिटर्न ({cs['avg_return_rate']}%) करते हैं।",
                "chart": fig,
                "takeaway_en": t_en,
                "takeaway_hi": t_hi,
            }

        # increase_revenue
        recs = self.biz["recommendations"]
        fig = go.Figure(
            go.Bar(
                x=[r["title_en"][:30] for r in recs],
                y=[float(re.sub(r"[^\d.]", "", r["impact_number"]) or 0) for r in recs],
                marker_color="#00897b",
            )
        )
        fig.update_layout(
            title="Estimated Revenue / Profit Recovery Opportunities" if lang == "en" else "कमाई और मुनाफा बढ़ाने के अवसर",
            xaxis_title="Action",
            yaxis_title=f"Potential Impact ({self.cur})",
        )
        t_en = f"Top 4 actions can protect or recover {recs[0]['impact_number']} to {recs[3]['impact_number']}."
        t_hi = f"ये 4 कदम {recs[0]['impact_number']} से {recs[3]['impact_number']} तक का मुनाफा बचा सकते हैं।"
        fig, t_en, t_hi = attach_takeaway(fig, t_en, t_hi, lang)
        return {
            "topic": "increase_revenue",
            "answer_en": "; ".join([f"{r['title_en']} ({r['impact_number']})" for r in recs]),
            "answer_hi": "; ".join([f"{r['title_hi']} ({r['impact_number']})" for r in recs]),
            "evidence": {"recommendations": recs},
            "reasoning_en": " ".join([r["detail_en"] for r in recs[:2]]),
            "reasoning_hi": " ".join([r["detail_hi"] for r in recs[:2]]),
            "chart": fig,
            "takeaway_en": t_en,
            "takeaway_hi": t_hi,
        }
