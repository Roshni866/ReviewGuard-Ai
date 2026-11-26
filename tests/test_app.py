"""Headless Streamlit tests of every page, with and without model artifacts."""
import sys

import pytest
from streamlit.testing.v1 import AppTest

from configs.settings import PROJECT_ROOT

PAGES = ["overview", "review_analyzer", "bulk_analysis", "model_insights", "dataset_explorer", "about"]


def _app(monkeypatch, root, synthetic=True):
    import streamlit as st

    monkeypatch.setenv("REVIEWGUARD_ROOT", str(root))
    if synthetic:
        monkeypatch.setenv("REVIEWGUARD_ALLOW_SYNTHETIC", "1")
    for name in [m for m in sys.modules if m == "components" or m.startswith("components.")]:
        del sys.modules[name]
    st.cache_data.clear()
    st.cache_resource.clear()
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)


@pytest.mark.parametrize("page", PAGES)
def test_pages_render(monkeypatch, synthetic_run, page):
    at = _app(monkeypatch, synthetic_run).run()
    at.switch_page(f"pages/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page", PAGES)
def test_pages_without_artifacts(monkeypatch, tmp_path, page):
    at = _app(monkeypatch, tmp_path, synthetic=False).run()
    at.switch_page(f"pages/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]
    if page in ("review_analyzer", "bulk_analysis"):
        assert "unavailable" in at.error[0].value
        assert not at.button


def test_analyzer_flow(monkeypatch, synthetic_run):
    at = _app(monkeypatch, synthetic_run).run()
    at.switch_page("pages/review_analyzer.py").run()
    at.button[0].click().run()
    assert "review text" in at.error[0].value
    at.text_area[0].input("I love this amazing product <script>alert(1)</script>")
    at.selectbox[0].set_value(5)
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert at.session_state["analysed"] == 1
    html = " ".join(m.value for m in at.markdown)
    assert "Final suspicion score" in html and "<script>" not in html
