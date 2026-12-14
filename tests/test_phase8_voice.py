"""Tests for Phase 8: Voice Agent text fallback, ReasonEngine routing, and TTS synthesis."""
from pathlib import Path

from src.voice.voice_agent import VoiceRetailAgent, synthesize_speech


def test_voice_agent_text_fallback_en_and_hi():
    agent = VoiceRetailAgent("config.yaml")
    res_en = agent.ask(text_query="Who will churn next?", lang="en", speak=False)
    assert res_en["topic"] == "who_will_churn"
    assert res_en["spoken_text"]
    assert res_en["chart"] is not None

    res_hi = agent.ask(text_query="हमारी कमाई कैसे बढ़ाएं?", lang="hi", speak=False)
    assert res_hi["topic"] == "increase_revenue"
    assert res_hi["spoken_text"]


def test_tts_synthesis_with_graceful_fallback(tmp_path):
    out = tmp_path / "test_hi.mp3"
    path = synthesize_speech("नमस्ते, इस महीने मुनाफा बढ़ा है।", lang="hi", output_path=out)
    # Either edge-tts or pyttsx3 succeeds, or returns None cleanly without crashing
    if path is not None:
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0
