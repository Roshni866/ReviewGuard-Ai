"""ReviewGuard AI - Streamlit entry point:  streamlit run app.py"""
import os
from pathlib import Path

import streamlit as st

from components import sidebar
from components.data import model_status
from configs.settings import get_paths
from scripts.fetch_models import fetch

st.set_page_config(page_title="ReviewGuard AI", layout="wide", initial_sidebar_state="auto")


def _setting(name: str) -> str | None:
    """Environment variable first, then Streamlit secrets (if a secrets file exists)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name)
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner="Downloading model files")
def _retrieve_models() -> str | None:
    """Fetch a checksummed model bundle when none is present and a source is configured."""
    paths = get_paths()
    url, digest = _setting("REVIEWGUARD_MODEL_URL"), _setting("REVIEWGUARD_MODEL_SHA256")
    if (paths.models / "manifest.json").is_file() or not (url and digest):
        return None
    try:
        fetch(url, digest, paths.models, _setting("REVIEWGUARD_MODEL_TOKEN"))
    except Exception as exc:  # shown to the user; predictions stay disabled
        return f"Model download failed: {type(exc).__name__}: {exc}"
    return None


download_error = _retrieve_models()
if download_error:
    st.error(download_error)
ROOT = Path(__file__).parent
st.html(f"<style>{(ROOT / 'styles' / 'main.css').read_text(encoding='utf-8')}</style>")

pages = [
    st.Page("pages/overview.py", title="Overview", default=True),
    st.Page("pages/review_analyzer.py", title="Review Analyzer"),
    st.Page("pages/bulk_analysis.py", title="Bulk Analysis"),
    st.Page("pages/model_insights.py", title="Model Insights"),
    st.Page("pages/dataset_explorer.py", title="Dataset Explorer"),
    st.Page("pages/about.py", title="About ReviewGuard"),
]
current = st.navigation(pages, position="hidden")
sidebar.render(pages)
if model_status()["synthetic"]:
    st.warning("Synthetic test models are loaded. Nothing shown here reflects real reviews.")
current.run()
