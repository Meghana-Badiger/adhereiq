"""Smoke test: every page of the Streamlit app renders without errors (AI switched off)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.mark.parametrize("page", ["views/overview.py", "views/explorer.py",
                                  "views/cohort_builder.py", "views/about.py"])
def test_page_renders(page, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.switch_page(page).run()
    assert not at.exception
    assert at.main  # page rendered something
