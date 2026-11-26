import streamlit as st

from components import architecture
from components.data import report
from components.metric_cards import page_header

page_header("About ReviewGuard", "ReviewGuard AI: a hybrid deep learning and machine learning framework "
            "for online review authenticity detection.")
audit, eda = report("label_audit.json"), report("eda_summary.json")
left, right = st.columns([3, 2])
with left:
    st.subheader("Objective")
    st.write("Identify potentially suspicious product reviews by combining textual patterns with reviewer and "
             "product behaviour, and show what contributed to each score. A prediction does not prove fraud.")
    st.subheader("Research motivation")
    st.write("Sellers have recruited buyers to post positive reviews in exchange for payment. Research on "
             "this market links evidence from recruitment groups, reviewer-product networks and platform "
             "removals. This project studies how far text and behaviour can recover those evidence signals.")
    st.subheader("Methodology")
    st.markdown(
        "1. Clean the data while keeping case and punctuation.\n"
        "2. Label a review suspicious only when product and reviewer evidence agree; label it non-suspicious only "
        "with affirmative evidence on both sides; exclude the rest.\n"
        "3. Build behavioural features from content, date and strictly earlier activity.\n"
        "4. Train baselines, a BiLSTM and XGBoost on a split sharing no product, reviewer or text.\n"
        "5. Fit logistic regression on out-of-fold probabilities; choose thresholds on validation; test once.")
    st.subheader("Dataset")
    st.write("Hollenbeck Amazon public reviews dataset (bretthollenbeck.com/fake-reviews-data)."
             + (f" This build used {eda['rows']:,} reviews, of which {audit['primary']['retained']:,} met the "
                "labelling rules." if eda and audit else ""))
with right:
    architecture.render()

st.subheader("Limitations")
st.markdown(
    "- Labels come from product-level and reviewer-level classifications, not verified review-level truth.\n"
    "- All suspicious examples come from flagged products and all non-suspicious ones from unflagged products, "
    "so models can learn product category, period or activity differences.\n"
    "- Reviewer classifications used behavioural patterns, which history features partly reconstruct.\n"
    "- Helpful votes accrue after posting and were observed when the data was collected.\n"
    "- Data ends in January 2021, covers Amazon only and is mostly English. Newer, AI-generated reviews were "
    "not studied.\n"
    "- Scores reflect the class balance of the labelled sample, not the prevalence of fake reviews in general.")
st.subheader("Ethical considerations")
st.markdown(
    "- Use scores to prioritise human review, never to remove content or penalise people automatically.\n"
    "- Writing style, language ability or being a new reviewer must not be read as dishonesty.\n"
    "- Reviewer identifiers are only used to look up past activity; the saved history stores hashed values. "
    "Hashing is pseudonymisation, not anonymisation.\n"
    "- Offer affected people a way to contest decisions.")
st.subheader("Research references")
st.markdown(
    "- He, S., Hollenbeck, B., & Proserpio, D. (2022). The Market for Fake Reviews. *Marketing Science*, 41(5), "
    "896-921. https://doi.org/10.1287/mksc.2022.1353\n"
    "- He, S., Hollenbeck, B., Overgoor, G., Proserpio, D., & Tosyali, A. (2022). Detecting fake-review buyers "
    "using network structure: Direct evidence from Amazon. *PNAS*, 119(47). https://doi.org/10.1073/pnas.2211932119\n"
    "- Feldman, E., Tosyali, A., & Overgoor, G. (2025). Addressing Large-scale Reviewer Recruitment on Amazon: "
    "A Reviewer-centric Approach to the Fake Review Problem. https://dx.doi.org/10.2139/ssrn.5156231\n"
    "- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). Bridging Language and Items for "
    "Retrieval and Recommendation. https://doi.org/10.48550/arXiv.2403.03952")
