"""Tests for Phase 6: Offline Bilingual Reason Engine across all 9 required topics."""
import pytest

from src.explain.reason_engine import ReasonEngine

TOPICS = [
    "total_profit_loss",
    "why_month_loss",
    "why_month_best",
    "who_will_churn",
    "why_customer_churn",
    "who_already_churned",
    "best_products",
    "valuable_customers",
    "increase_revenue",
]


@pytest.mark.parametrize("topic", TOPICS)
def test_reason_engine_all_topics(topic):
    engine = ReasonEngine("config.yaml")
    res = engine.answer(topic)
    assert res["topic"] == topic
    assert len(res["answer_en"]) > 10
    assert len(res["answer_hi"]) > 10
    assert len(res["reasoning_en"]) > 10
    assert len(res["reasoning_hi"]) > 10
    assert res["evidence"]
    assert res["chart"] is not None
    assert res["chart"].layout.title.text
    assert res["takeaway_en"] and res["takeaway_hi"]


def test_reason_engine_natural_language_routing():
    engine = ReasonEngine("config.yaml")
    res = engine.answer("Why was March a loss or low profit month?")
    assert res["topic"] == "why_month_loss"
    res_hi = engine.answer("हमारी कमाई कैसे बढ़ाएं?")
    assert res_hi["topic"] == "increase_revenue"
