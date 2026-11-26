"""Cards and small HTML building blocks. All dynamic text is escaped."""
from __future__ import annotations

from html import escape

import streamlit as st

from configs.settings import COLORS

CATEGORY_COLORS = {"Lower Suspicion": COLORS["low"], "Moderate Suspicion": COLORS["neutral"],
                   "Higher Suspicion": COLORS["suspicious"]}


def page_header(title: str, lead: str) -> None:
    st.title(title)
    st.markdown(f'<p class="rg-lead">{escape(lead)}</p>', unsafe_allow_html=True)


def metric_row(cards: list[tuple]) -> None:
    """cards: (label, value, note[, color])"""
    html = "".join(
        f'<div class="rg-card"><div class="rg-metric-label">{escape(str(c[0]))}</div>'
        f'<div class="rg-metric-value" style="color:{c[3] if len(c) > 3 else COLORS["text"]}">{escape(str(c[1]))}</div>'
        f'<div class="rg-metric-note">{escape(str(c[2]))}</div></div>' for c in cards)
    st.markdown(f'<div class="rg-grid">{html}</div>', unsafe_allow_html=True)


def score_card(result: dict) -> None:
    p, t = result["final_probability"], result["thresholds"]
    color = CATEGORY_COLORS[result["category"]]
    lo, hi = t["low"] * 100, t["high"] * 100
    scale = (f"linear-gradient(90deg,#BFE3DF 0 {lo}%,#D5DBE4 {lo}% {hi}%,#F2CFC1 {hi}% 100%)")
    st.markdown(
        f'<div class="rg-card"><div class="rg-metric-label">Final suspicion score</div>'
        f'<div class="rg-score" style="color:{color}">{p:.1%}</div>'
        f'<span class="rg-chip" style="color:{color}">{escape(result["category"])}</span>&nbsp; '
        f'<b>{escape(result["classification"])}</b>'
        f'<div class="rg-scale" style="background:{scale}"><div class="rg-marker" style="left:{p * 100:.2f}%"></div></div>'
        f'<div class="rg-metric-note">Lower below {t["low"]:.1%} &middot; Higher from {t["high"]:.1%} &middot; '
        f'Flagging threshold {t["decision"]:.1%} (all chosen on validation data)</div></div>',
        unsafe_allow_html=True)


def probability_bars(items: list[tuple[str, float, str]]) -> None:
    html = "".join(
        f'<div style="margin-bottom:.8rem"><div class="rg-row" style="border:0;padding:0"><span>{escape(n)}</span>'
        f'<b>{p:.1%}</b></div><div class="rg-bar"><div style="width:{p * 100:.1f}%;background:{c}"></div></div></div>'
        for n, p, c in items)
    st.markdown(f'<div class="rg-card">{html}</div>', unsafe_allow_html=True)


def key_values(rows: list[tuple[str, str]]) -> None:
    html = "".join(f'<div class="rg-row"><span>{escape(str(k))}</span><span><b>{escape(str(v))}</b></span></div>'
                   for k, v in rows)
    st.markdown(f'<div class="rg-card">{html}</div>', unsafe_allow_html=True)
