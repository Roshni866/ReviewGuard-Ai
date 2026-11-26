"""Plotly charts sharing one visual template."""
from __future__ import annotations

import re

import plotly.graph_objects as go
import streamlit as st

from configs.settings import COLORS, MODEL_LABELS

SERIES = [COLORS["primary"], COLORS["secondary"], COLORS["suspicious"], COLORS["neutral"], "#B08968", "#8AA29E"]
LABEL_COLORS = {"Likely suspicious": COLORS["suspicious"], "Likely non-suspicious": COLORS["low"],
                "Ambiguous": "#B8C2CF", "Lower Suspicion": COLORS["low"],
                "Moderate Suspicion": COLORS["neutral"], "Higher Suspicion": COLORS["suspicious"]}
MODEL_COLORS = dict(zip(MODEL_LABELS, ["#64748B", "#B08968", "#8AA29E", "#D97757", "#7565C8", "#239B8E"]))


def show(fig: go.Figure, title: str, height: int = 340, key: str | None = None) -> None:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["text"]), x=0.02, y=0.97),
        height=height, margin=dict(l=16, r=16, t=52, b=16), paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"], font=dict(family="Inter, sans-serif", size=12, color=COLORS["text"]),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0), colorway=SERIES)
    fig.update_xaxes(gridcolor=COLORS["border"], zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=COLORS["border"], zeroline=False, automargin=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", key or title)
    with st.container(border=True, key=f"card-{slug}"):
        st.plotly_chart(fig, width="stretch", theme=None, key=key or title,
                        config={"displayModeBar": False})


def bar(data: dict, title: str, color: str = COLORS["primary"], horizontal: bool = False,
        height: int = 340, log: bool = False, key: str | None = None) -> None:
    names, values = list(data), list(data.values())
    colors = [LABEL_COLORS.get(n, color) for n in names]
    trace = go.Bar(x=values if horizontal else names, y=names if horizontal else values,
                   marker_color=colors, orientation="h" if horizontal else "v")
    fig = go.Figure(trace)
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    else:
        fig.update_xaxes(type="category")
    if log:
        fig.update_yaxes(type="log")
    show(fig, title, height, key)


def donut(data: dict, title: str, key: str | None = None) -> None:
    fig = go.Figure(go.Pie(labels=list(data), values=list(data.values()), hole=0.64, sort=False,
                           marker_colors=[LABEL_COLORS.get(n, COLORS["neutral"]) for n in data],
                           textinfo="percent"))
    show(fig, title, 340, key)


def trend(monthly: dict, title: str) -> None:
    fig = go.Figure()
    for name, values in monthly.items():
        if name != "month":
            fig.add_scatter(x=monthly["month"], y=values, name=name, mode="lines", stackgroup="a",
                            line=dict(width=1, color=LABEL_COLORS.get(name, COLORS["neutral"])))
    show(fig, title)


def model_comparison(results: dict, metrics: dict, title: str) -> None:
    fig = go.Figure()
    names = [MODEL_LABELS[m] for m in results]
    for (key, label), color in zip(metrics.items(), SERIES):
        fig.add_bar(name=label, y=names, x=[r["test"][key] for r in results.values()], marker_color=color,
                    orientation="h")
    fig.update_layout(barmode="group")
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(autorange="reversed")
    show(fig, title, 80 + 52 * len(names) + 26 * len(metrics))


def curve(results: dict, x: str, y: str, auc: str, title: str, baseline: float | None) -> None:
    fig = go.Figure()
    for name, r in results.items():
        fig.add_scatter(x=r["curves"][x], y=r["curves"][y], mode="lines",
                        name=f"{MODEL_LABELS[name]} ({r['test'][auc]:.3f})",
                        line=dict(color=MODEL_COLORS[name], width=2))
    if baseline is None:
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="#B8C2CF"))
    else:
        fig.add_hline(y=baseline, line_dash="dash", line_color="#B8C2CF",
                      annotation_text=f"prevalence {baseline:.2f}")
    fig.update_xaxes(title=x.upper() if x == "fpr" else "Recall")
    fig.update_yaxes(title="TPR" if y == "tpr" else "Precision")
    show(fig, title, 480)


def confusion(matrix: list[list[int]], title: str) -> None:
    classes = ["Non-susp.", "Suspicious"]
    totals = [max(sum(r), 1) for r in matrix]
    share = [[v / totals[i] for v in row] for i, row in enumerate(matrix)]
    fig = go.Figure(go.Heatmap(
        z=share, x=classes, y=classes, zmin=0, zmax=1, showscale=False,
        colorscale=[[0, "#F5F7FA"], [1, COLORS["primary"]]],
        text=[[f"{v:,}<br>{share[i][j]:.0%}" for j, v in enumerate(row)] for i, row in enumerate(matrix)],
        texttemplate="%{text}", hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed", title="Label")
    fig.update_xaxes(title="Predicted")
    show(fig, title, 300)


def signed_bar(items: list[tuple[str, float, str]], title: str, x_title: str) -> None:
    """items: (name, value, color)."""
    fig = go.Figure(go.Bar(x=[i[1] for i in items], y=[i[0] for i in items], orientation="h",
                           marker_color=[i[2] for i in items]))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=x_title, zeroline=True, zerolinecolor=COLORS["neutral"])
    show(fig, title, max(260, 28 * len(items) + 110))
