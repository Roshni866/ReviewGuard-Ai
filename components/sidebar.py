"""Navy sidebar with brand, navigation and model status."""
from __future__ import annotations

import streamlit as st

from components.data import model_status


def render(pages: list) -> None:
    with st.sidebar:
        st.markdown('<p class="rg-brand">Review<span>Guard</span> AI</p>'
                    '<p class="rg-sub">Review authenticity screening</p>', unsafe_allow_html=True)
        for page in pages:
            st.page_link(page)
        s = model_status()
        color, label = ("#269B8F", "Models ready") if s["ready"] else ("#D97757", "Models unavailable")
        if s["synthetic"]:
            color, label = "#D97757", "SYNTHETIC TEST MODELS"
        note = s["detail"] if s["ready"] else "See the Overview page for details."
        st.markdown(f'<div class="rg-status"><span class="rg-dot" style="background:{color}"></span>'
                    f'<b>{label}</b><br>{note}<br>Scores indicate suspicion, not proof of fraud.</div>',
                    unsafe_allow_html=True)
