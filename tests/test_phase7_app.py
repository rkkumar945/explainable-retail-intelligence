"""Tests for Phase 7: Streamlit App data loading and headless AppTest rendering."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_cleanly():
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
