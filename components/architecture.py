"""Hybrid architecture diagram."""
import streamlit as st


def render() -> None:
    node = lambda title, sub: f'<div class="rg-node">{title}<small>{sub}</small></div>'
    arrow = '<div class="rg-arrow">&#8595;</div>'
    branch = lambda a, b, c, d: f'<div class="rg-flow">{node(a, b)}{arrow}{node(c, d)}</div>'
    st.markdown(
        '<div class="rg-card"><div class="rg-flow">' + node("Review input", "title, text, structured fields") + arrow
        + '<div class="rg-split">'
        + branch("BiLSTM", "title and text tokens", "Text probability", "0 to 1")
        + branch("XGBoost", "content, date and past activity", "Behaviour probability", "0 to 1")
        + "</div>" + arrow + node("Logistic regression fusion", "trained on out-of-fold probabilities") + arrow
        + node("Final suspicion score", "category from validation thresholds") + "</div></div>",
        unsafe_allow_html=True)
