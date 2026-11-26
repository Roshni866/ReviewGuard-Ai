import hashlib
import io

import pandas as pd
import streamlit as st

from components import charts
from components.data import PATHS, require_predictor
from components.metric_cards import metric_row, page_header
from components.tables import table
from configs.settings import COLORS, PROJECT_ROOT
from src.inference.predictor import HIGH, LOW, MAX_BATCH_ROWS, MODERATE, InputError, safe_for_spreadsheet

page_header("Bulk Analysis", f"Upload a CSV of up to {MAX_BATCH_ROWS:,} reviews. Only review text is "
            "required; missing optional information is treated as unknown.")
model = require_predictor()

with st.expander("Accepted columns"):
    st.markdown("**Required:** `review_text`  \n**Optional:** `review_title`, `review_rating`, `review_date`, "
                "`number_of_helpful`, `number_of_photos`, `product_title`, `asin`, `reviewer_id`, `review_id`  \n"
                "Rows in the same file that share a reviewer or product and have earlier dates are used as "
                "past activity.")
    sample = PROJECT_ROOT / "demo_data" / "sample_reviews.csv"
    if sample.is_file():
        st.download_button("Download sample CSV", sample.read_bytes(), "sample_reviews.csv", "text/csv")

upload = st.file_uploader("CSV file", type=["csv"])
if upload is None:
    st.session_state.pop("bulk", None)
    st.stop()

content = upload.getvalue()
digest = hashlib.sha256(content).hexdigest()
if st.button("Run analysis"):
    try:
        try:
            frame = pd.read_csv(io.BytesIO(content), dtype=str, encoding="utf-8-sig")
        except UnicodeDecodeError:
            frame = pd.read_csv(io.BytesIO(content), dtype=str, encoding="latin-1")
        with st.spinner(f"Scoring {len(frame):,} rows"):
            out = model.predict_frame(frame)
        st.session_state["bulk"] = (digest, out)
        scored = out[out.status == "scored"]
        st.session_state["analysed"] = st.session_state.get("analysed", 0) + len(scored)
        st.session_state.setdefault("recent", []).extend(
            {"Source": upload.name, "Title": r.review_title or r.review_text[:60],
             "Score": float(r.suspicion_score), "Category": r.category} for r in scored.tail(10).itertuples())
    except InputError as exc:
        st.session_state.pop("bulk", None)
        st.error(str(exc))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        st.session_state.pop("bulk", None)
        st.error(f"The file could not be parsed as CSV: {exc}")

stored = st.session_state.get("bulk")
if stored and stored[0] == digest:
    out = stored[1]
    scored = out[out.status == "scored"]
    counts = {c: int((scored.category == c).sum()) for c in (LOW, MODERATE, HIGH)}
    metric_row([
        ("Total records", f"{len(out):,}", f"{len(out) - len(scored):,} not scored"),
        (LOW, f"{counts[LOW]:,}", "records", COLORS["low"]),
        (MODERATE, f"{counts[MODERATE]:,}", "records", COLORS["neutral"]),
        (HIGH, f"{counts[HIGH]:,}", "records", COLORS["suspicious"]),
        ("Average suspicion score", f"{scored.suspicion_score.mean():.1%}" if len(scored) else "n/a",
         "scored records"),
    ])
    if len(scored):
        left, right = st.columns(2)
        with left:
            charts.donut(counts, "Records by category", key="bulk_donut")
        with right:
            bins = pd.cut(scored.suspicion_score, [i / 10 for i in range(11)], include_lowest=True)
            hist = bins.value_counts(sort=False)
            charts.bar({f"{i * 10}-{i * 10 + 10}%": int(v) for i, v in enumerate(hist)},
                       "Score distribution", key="bulk_hist")
    errors = out[out.status != "scored"]
    if len(errors):
        st.warning(f"{len(errors):,} row(s) could not be scored. See the error column.")
    st.subheader("Results")
    columns = ["row_number", "review_title", "review_text", "suspicion_score", "category", "classification",
               "text_probability", "behaviour_probability", "reviewer_history", "product_history", "status", "error"]
    table(out[columns], column_config={
        "suspicion_score": st.column_config.ProgressColumn("suspicion_score", min_value=0.0, max_value=1.0,
                                                           format="%.3f")})
    st.download_button("Download results CSV", safe_for_spreadsheet(out).to_csv(index=False).encode("utf-8"),
                       "reviewguard_results.csv", "text/csv")
