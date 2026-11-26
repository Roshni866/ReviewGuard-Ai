import datetime as dt
from html import escape

import streamlit as st

from components import charts
from components.data import report, require_predictor
from components.metric_cards import key_values, page_header, probability_bars, score_card
from configs.settings import COLORS
from src.inference.predictor import InputError

page_header("Review Analyzer", "Score one review. Optional fields add context; leaving them empty "
            "is treated as unknown, never as a sign of suspicious activity.")
model = require_predictor()

with st.form("analyse"):
    left, right = st.columns([3, 2])
    with left:
        product = st.text_input("Product name", placeholder="Exact product title helps find past activity")
        title = st.text_input("Review title")
        text = st.text_area("Review text", height=190, max_chars=20000)
    with right:
        rating = st.selectbox("Star rating", [1, 2, 3, 4, 5], index=None, placeholder="Select a rating")
        a, b = st.columns(2)
        helpful = a.number_input("Helpful votes", min_value=0, value=None, step=1, placeholder="Unknown")
        photos = b.number_input("Number of photos", min_value=0, value=None, step=1, placeholder="Unknown")
        reviewer = st.text_input("Reviewer ID (optional)")
        date = st.date_input("Review date (optional)", value=None, min_value=dt.date(1995, 1, 1),
                             max_value=dt.date.today())
    submitted = st.form_submit_button("Analyse review")

if submitted:
    if not text.strip():
        st.error("Enter the review text.")
        st.session_state.pop("result", None)
    elif rating is None:
        st.error("Select a star rating.")
        st.session_state.pop("result", None)
    else:
        try:
            with st.spinner("Analysing"):
                result = model.predict_one({
                    "product_title": product, "review_title": title, "review_text": text,
                    "review_rating": rating, "number_of_helpful": helpful, "number_of_photos": photos,
                    "reviewer_id": reviewer, "review_date": None if date is None else date.isoformat()})
            st.session_state["result"] = result
            st.session_state["analysed"] = st.session_state.get("analysed", 0) + 1
            st.session_state.setdefault("recent", []).append({
                "Source": "Single", "Title": title or text[:60], "Score": result["final_probability"],
                "Category": result["category"]})
        except InputError as exc:
            st.error(str(exc))
            st.session_state.pop("result", None)

result = st.session_state.get("result")
if result:
    st.subheader("Assessment")
    left, right = st.columns([3, 2])
    with left:
        score_card(result)
    with right:
        probability_bars([("Text model (BiLSTM)", result["text_probability"], COLORS["secondary"]),
                          ("Behaviour model (XGBoost)", result["behaviour_probability"], COLORS["primary"]),
                          ("Fused score", result["final_probability"], COLORS["suspicious"])])
    used = {k: v["state"] == "available" for k, v in result["history"].items()}
    scenarios = {s["scenario"]: s for s in report("input_availability.json") or []}
    key = ("No history (typical single review without identifiers)" if not any(used.values())
           else "No product history" if not used["product"] else None)
    if key and key in scenarios:
        s = scenarios[key]
        st.warning(f"Reduced reliability: without {'any' if not any(used.values()) else 'product'} history, "
                   f"held-out testing showed ROC-AUC {s['roc_auc']:.2f} and wrongly flagged "
                   f"{s['flagged_share_of_non_suspicious']:.0%} of non-suspicious reviews (with full information: "
                   f"{scenarios['All information (as evaluated)']['flagged_share_of_non_suspicious']:.0%}).")
    for message in result["warnings"]:
        st.warning(message)
    st.caption("The score reflects similarity to evidence-labelled examples. About 80% of training reviews "
               "were labelled suspicious, so scores run high: read them against the thresholds shown, not "
               "against 50%. It is not the probability that this reviewer committed fraud.")

    st.subheader("Information available")
    left, right = st.columns(2)
    with left:
        key_values([(f"{k.title()} history", v["state"]) for k, v in result["history"].items()])
        st.caption(" ".join(f"{k.title()}: {v['detail']}" for k, v in result["history"].items()))
    with right:
        missing = result["missing_features"]
        st.info(f"{len(missing)} behavioural input(s) unknown. Missing information is not evidence of "
                "suspicious activity, although it limits what the model can assess.")
        if missing:
            with st.expander("Unknown inputs"):
                st.write("; ".join(missing))

    ex = result.get("explanations")
    if ex:
        st.subheader("Explanations")
        words, behaviour, fusion = st.tabs(["Text", "Behaviour", "Fusion contributions"])
        with words:
            tokens = [t for t in ex["text"]["tokens"]]
            peak = max((abs(t["effect"]) for t in tokens), default=0) or 1.0
            spans = []
            for t in tokens:
                if t["token"] == "<sep>":
                    spans.append("<br>")
                    continue
                rgb = "217,119,87" if t["effect"] > 0 else "38,155,143"
                alpha = min(abs(t["effect"]) / peak, 1) * 0.6
                spans.append(f'<span class="rg-tok" style="background:rgba({rgb},{alpha:.2f})" '
                             f'title="{t["effect"]:+.3f}">{escape(t["token"])}</span>')
            st.markdown(f'<div class="rg-card rg-text">{" ".join(spans)}</div>', unsafe_allow_html=True)
            st.caption(f"{ex['text']['method']}. Orange raised the text score, teal lowered it. Highlighted words "
                       "are model sensitivities; they do not prove deception."
                       + (" Only the first part of this long review is read by the text model."
                          if ex["text"]["truncated"] else ""))
            top = sorted(tokens, key=lambda t: -abs(t["effect"]))[:10]
            charts.signed_bar([(f"{t['token']} ({t['position'] + 1})", t["effect"],
                                COLORS["suspicious"] if t["effect"] > 0 else COLORS["low"]) for t in top],
                              "Most influential tokens", "Change in log-odds")
        with behaviour:
            def label(d):
                value = "unknown" if not d["available"] else f"{d['value']:.3g}"
                return f"{d['description']} = {value}"

            known = [d for d in ex["behaviour"] if d["available"]][:10]
            charts.signed_bar([(label(d), d["shap"], COLORS["suspicious"] if d["shap"] > 0 else COLORS["low"])
                               for d in known], "SHAP contributions of known inputs", "Log-odds")
            unknown = [d for d in ex["behaviour"] if not d["available"]]
            if unknown:
                st.caption(f"Combined contribution of unknown inputs: {sum(d['shap'] for d in unknown):+.3f} "
                           "log-odds. This is how the model treats absent data, not a finding about the review.")
        with fusion:
            c = ex["fusion"]
            charts.signed_bar([("Text model", c["text"], COLORS["secondary"]),
                               ("Behaviour model", c["behaviour"], COLORS["primary"])],
                              "Shift from the average training review", "Log-odds")
            st.caption("Each bar is the fusion weight times the gap between this probability and its "
                       "average on the out-of-fold training predictions.")
