import pandas as pd
import streamlit as st

from components import charts
from components.data import model_status, report
from components.metric_cards import metric_row, page_header
from components.tables import table
from configs.settings import COLORS

page_header("Overview", "Screening online product reviews for potentially suspicious patterns. "
            "A score is a prompt for human review and never proof of fraud.")
eda, audit, results = report("eda_summary.json"), report("label_audit.json"), report("model_results.json")
status = model_status()
history = st.session_state.get("recent", [])

metric_row([
    ("Total reviews", f"{eda['rows']:,}" if eda else "Not computed", "in the source dataset"),
    ("Likely suspicious (evidence label)", f"{audit['primary']['suspicious']:,}" if audit else "Not computed",
     f"of {audit['primary']['retained']:,} labelled reviews" if audit else "run the pipeline",
     COLORS["suspicious"]),
    ("Reviews analysed", f"{st.session_state.get('analysed', 0):,}", "in this browser session"),
    ("Model status", "Ready" if status["ready"] else "Unavailable", status["detail"][:60] if status["ready"]
     else "details below", COLORS["low"] if status["ready"] else COLORS["suspicious"]),
])
if not status["ready"]:
    st.error(status["detail"])
if not eda:
    st.info("Dataset statistics appear after running `python -m src.pipeline prepare`.")
else:
    left, right = st.columns([2, 3])
    with left:
        charts.donut(eda["label_distribution"], "Evidence label distribution")
    with right:
        recent_months = eda["monthly_by_label"]
        start = max(0, len(recent_months["month"]) - 60)
        charts.trend({k: v[start:] for k, v in recent_months.items()}, "Reviews per month (last 60 months of data)")
    left, right = st.columns([2, 3])
    with left:
        charts.bar(eda["rating_distribution"], "Rating distribution")
    with right:
        if results:
            charts.model_comparison(results, {"roc_auc": "ROC-AUC", "macro_f1": "Macro-F1"},
                                    "Model comparison (held-out test)")
        else:
            st.info("Model comparison appears after training and evaluation.")
    st.caption("Ambiguous means insufficient evidence, not genuine. Only labelled reviews are used for training.")

st.subheader("Recently analysed reviews")
if history:
    table(pd.DataFrame(history[::-1][:10]),
          column_config={"Score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")})
else:
    st.caption("Nothing analysed in this session yet.")
    st.page_link("pages/review_analyzer.py", label="Analyse a review")
