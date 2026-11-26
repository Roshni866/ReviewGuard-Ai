import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts
from components.data import PATHS, report
from components.metric_cards import metric_row, page_header
from components.tables import table

page_header("Dataset Explorer", "Statistics computed from the Hollenbeck Amazon public reviews file by the "
            "preprocessing pipeline.")
eda, audit = report("eda_summary.json"), report("label_audit.json")
if not eda:
    st.info("No statistics yet. Place the dataset in `data/raw` and run `python -m src.pipeline prepare`.")
    st.stop()

metric_row([("Reviews", f"{eda['rows']:,}", f"{eda['columns']} columns"),
            ("Products", f"{eda['unique_products']:,}", "unique ASINs"),
            ("Reviewers", f"{eda['unique_reviewers']:,}", "unique IDs"),
            ("Date range", f"{eda['date_min'][:4]} - {eda['date_max'][:4]}",
             f"{eda['date_min']} to {eda['date_max']}")])
summary, missing, activity, labels, quality = st.tabs(
    ["Summary", "Missingness", "Reviewers and products", "Labels", "Data quality report"])

with summary:
    left, right = st.columns(2)
    with left:
        charts.bar(eda["rating_distribution"], "Ratings", key="ds_rating")
    with right:
        charts.bar(eda["year_distribution"], "Reviews by year", key="ds_year")
    charts.bar(eda["text_length_words"], "Review length in words")
    corr = eda["correlation"]
    fig = go.Figure(go.Heatmap(z=corr["values"], x=corr["columns"], y=corr["columns"], zmid=0,
                               colorscale=[[0, "#7565C8"], [0.5, "#F5F7FA"], [1, "#239B8E"]],
                               texttemplate="%{z:.2f}"))
    charts.show(fig, "Spearman correlation of numeric variables", 480)
with missing:
    miss = dict(sorted(((k, v) for k, v in eda["missing_pct"].items()), key=lambda kv: -kv[1]))
    charts.bar({k: v for k, v in miss.items() if v > 0}, "Missing values (%)", horizontal=True, height=420)
    table(pd.DataFrame([{"Column": c, "Type": eda["dtypes"][c], "Missing %": v,
                         "Unique values": eda["unique_values"][c]} for c, v in miss.items()]))
with activity:
    left, right = st.columns(2)
    with left:
        charts.bar(eda["reviewer_frequency"], "Reviewers by review count (log scale)", log=True)
    with right:
        charts.bar(eda["product_frequency"], "Products by review count")
with labels:
    left, right = st.columns(2)
    with left:
        charts.bar(eda["label_distribution"], "Label states", key="ds_labels")
    with right:
        if audit:
            table(pd.DataFrame([{"Rule": k, **v} for k, v in audit["variants"].items()]))
            table(pd.DataFrame(audit["ambiguous_reasons"].items(), columns=["Why ambiguous", "Reviews"]))
    st.subheader("Labelled classes compared")
    chars = pd.DataFrame(eda["class_characteristics"]).round(3)
    table(chars.rename_axis("Measure").reset_index())
    st.caption("Differences partly reflect how evidence was collected. They are confounders, not proof of deception.")
    audit_file = PATHS.reports / "label_audit_report.md"
    if audit_file.is_file():
        with st.expander("Label audit report"):
            st.markdown(audit_file.read_text(encoding="utf-8"))
with quality:
    path = PATHS.reports / "data_quality_report.md"
    if path.is_file():
        st.markdown(path.read_text(encoding="utf-8"))
