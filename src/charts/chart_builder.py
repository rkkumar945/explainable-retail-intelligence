"""Reusable Plotly chart builders with titles, labelled axes, and bilingual takeaways."""
from __future__ import annotations

from typing import Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def attach_takeaway(
    fig: go.Figure, takeaway_en: str, takeaway_hi: str, lang: str = "en"
) -> Tuple[go.Figure, str, str]:
    """Attach a bilingual takeaway annotation/metadata to a Plotly figure."""
    caption = takeaway_hi if lang == "hi" else takeaway_en
    fig.update_layout(
        margin=dict(l=40, r=20, t=65, b=65),
        annotations=[
            dict(
                text=caption,
                xref="paper",
                yref="paper",
                x=0,
                y=-0.18,
                showarrow=False,
                font=dict(size=12, color="#444"),
            )
        ],
    )
    return fig, takeaway_en, takeaway_hi


def chart_monthly_profit_timeline(
    waterfall_df: pd.DataFrame, currency: str = "₹", lang: str = "en"
) -> Tuple[go.Figure, str, str]:
    """Monthly revenue and profit bar/line chart with peak/dip highlights."""
    colors = ["#2e7d32" if p >= 0 else "#c62828" for p in waterfall_df["profit"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=waterfall_df["month_label"],
            y=waterfall_df["profit"],
            name="Profit" if lang == "en" else "मुनाफा",
            marker_color=colors,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=waterfall_df["month_label"],
            y=waterfall_df["revenue"],
            name="Revenue" if lang == "en" else "बिक्री",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#1565c0", width=2.5),
        )
    )
    fig.update_layout(
        title="Monthly Profit & Revenue Trend" if lang == "en" else "मासिक मुनाफा और बिक्री का ट्रेंड",
        xaxis_title="Month" if lang == "en" else "महीना",
        yaxis_title=f"Profit ({currency})",
        yaxis2=dict(title=f"Revenue ({currency})", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12),
    )
    best = waterfall_df.loc[waterfall_df["profit"].idxmax()]
    worst = waterfall_df.loc[waterfall_df["profit"].idxmin()]
    takeaway_en = f"Best: {best['month_label']} ({currency}{best['profit']:,.0f}); Lowest: {worst['month_label']} ({currency}{worst['profit']:,.0f})."
    takeaway_hi = f"सबसे अच्छा: {best['month_label']} ({currency}{best['profit']:,.0f}); सबसे कम: {worst['month_label']} ({currency}{worst['profit']:,.0f})।"
    return attach_takeaway(fig, takeaway_en, takeaway_hi, lang)


def chart_profit_waterfall(
    row: pd.Series, currency: str = "₹", lang: str = "en"
) -> Tuple[go.Figure, str, str]:
    """Contribution waterfall for a single month's profit change."""
    labels = [
        "Volume",
        "Price",
        "Discounts",
        "Returns",
        "New vs Repeat",
        "Region",
        "Product Mix",
        "Net Change",
    ]
    vals = [
        row["volume_effect"],
        row["price_effect"],
        row["discount_effect"],
        row["returns_effect"],
        row["new_vs_repeat_effect"],
        row["region_effect"],
        row["product_mix_effect"],
        row["profit_change"],
    ]
    measures = ["relative"] * 7 + ["total"]
    fig = go.Figure(
        go.Waterfall(
            x=labels,
            y=vals,
            measure=measures,
            increasing=dict(marker=dict(color="#2e7d32")),
            decreasing=dict(marker=dict(color="#c62828")),
            totals=dict(marker=dict(color="#1565c0")),
        )
    )
    fig.update_layout(
        title=f"Why Profit Changed in {row['month_label']}" if lang == "en" else f"{row['month_label']} में मुनाफा क्यों बदला",
        xaxis_title="Driver" if lang == "en" else "कारण",
        yaxis_title=f"Profit Impact ({currency})",
    )
    return attach_takeaway(fig, row["reason_en"], row["reason_hi"], lang)


def chart_top_bottom_products(
    prod_df: pd.DataFrame, currency: str = "₹", lang: str = "en"
) -> Tuple[go.Figure, str, str]:
    """Horizontal bar chart of top 5 profitable vs bottom 5 products."""
    top5 = prod_df.nlargest(5, "profit")
    bot5 = prod_df.nsmallest(5, "profit")
    combined = pd.concat([bot5, top5]).drop_duplicates(subset=["product_id"]).sort_values("profit")
    colors = ["#c62828" if p < 0 else "#2e7d32" for p in combined["profit"]]
    fig = go.Figure(
        go.Bar(
            x=combined["profit"],
            y=combined["product_name"],
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Top & Bottom Products by Profit" if lang == "en" else "मुनाफे के हिसाब से शीर्ष और निचले प्रोडक्ट्स",
        xaxis_title=f"Total Profit ({currency})",
        yaxis_title="Product" if lang == "en" else "प्रोडक्ट",
    )
    best_p = top5.iloc[0]
    worst_p = bot5.iloc[0]
    takeaway_en = f"Top earner: {best_p['product_name']} ({currency}{best_p['profit']:,.0f}); Worst: {worst_p['product_name']} ({currency}{worst_p['profit']:,.0f})."
    takeaway_hi = f"सबसे ज्यादा मुनाफा: {best_p['product_name']} ({currency}{best_p['profit']:,.0f}); सबसे कम: {worst_p['product_name']} ({currency}{worst_p['profit']:,.0f})।"
    return attach_takeaway(fig, takeaway_en, takeaway_hi, lang)


def chart_rfm_segments(
    rfm_df: pd.DataFrame, currency: str = "₹", lang: str = "en"
) -> Tuple[go.Figure, str, str]:
    """Customer segment profit and headcount chart."""
    seg = (
        rfm_df.groupby("segment", as_index=False)
        .agg(customers=("customer_id", "count"), total_profit=("total_profit", "sum"))
        .sort_values("total_profit", ascending=False)
    )
    fig = px.bar(
        seg,
        x="segment",
        y="total_profit",
        text="customers",
        title="Customer Segments by Profit" if lang == "en" else "मुनाफे के अनुसार ग्राहक सेगमेंट",
        labels={"segment": "Segment", "total_profit": f"Total Profit ({currency})"},
    )
    top_seg = seg.iloc[0]
    takeaway_en = f"{top_seg['segment']} leads with {top_seg['customers']:,} customers generating {currency}{top_seg['total_profit']:,.0f}."
    takeaway_hi = f"{top_seg['segment']} सबसे आगे है जहाँ {top_seg['customers']:,} ग्राहकों ने {currency}{top_seg['total_profit']:,.0f} का मुनाफा दिया।"
    return attach_takeaway(fig, takeaway_en, takeaway_hi, lang)
