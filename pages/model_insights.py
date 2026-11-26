import pandas as pd
import streamlit as st

from components import architecture, charts
from components.data import PATHS, report
from components.metric_cards import page_header
from components.tables import metrics_table, table
from configs.settings import COLORS, MODEL_LABELS
from src.features.behavioural_features import FEATURE_DESCRIPTIONS

page_header("Model Insights", "Measured results from the last evaluation run. Labels are evidence-derived, "
            "so these measure agreement with those labels rather than verified fraud.")
results = report("model_results.json")
if not results:
    st.info("No evaluation results yet. Run `python -m src.pipeline all`.")
    architecture.render()
    st.stop()

status = report("training_status.json") or {}
for name, s in status.items():
    if s["status"] != "trained":
        st.error(f"{MODEL_LABELS.get(name, name)} failed to train: {s['error']}")

compare, curves, behaviour, ablation, robust, design = st.tabs(
    ["Comparison", "Curves and errors", "Features", "Ablation", "Robustness", "Architecture"])

with compare:
    part = st.radio("Result set", ["test", "validation"], horizontal=True,
                    format_func={"test": "Held-out test", "validation": "Validation"}.get)
    metrics_table({m: r[part] for m, r in results.items()})
    first = next(iter(results.values()))[part]
    st.caption(f"{first['n']:,} reviews, {first['prevalence']:.1%} labelled suspicious. Positive class: likely "
               "suspicious. Thresholds were chosen on validation, so validation threshold metrics are optimistic.")
    charts.model_comparison(results, {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                                      "balanced_accuracy": "Balanced accuracy"}, "Held-out test comparison")
    intervals = [{"Model": MODEL_LABELS[m],
                  "ROC-AUC 95% interval": "{:.3f} - {:.3f}".format(*r["test"]["roc_auc_ci95"]),
                  "PR-AUC 95% interval": "{:.3f} - {:.3f}".format(*r["test"]["pr_auc_ci95"])}
                 for m, r in results.items() if r["test"].get("roc_auc_ci95")]
    if intervals:
        table(pd.DataFrame(intervals))
        st.caption("Bootstrap over test products.")

    availability = report("input_availability.json")
    if availability:
        st.subheader("When information is missing")
        table(pd.DataFrame([{"Scenario": s["scenario"], "ROC-AUC": s["roc_auc"], "Precision": s["precision"],
                             "Recall": s["recall"], "Macro-F1": s["macro_f1"],
                             "Non-suspicious wrongly flagged": s["flagged_share_of_non_suspicious"]}
                            for s in availability]))
        st.caption("Deployed hybrid model on the held-out test set with inputs hidden at prediction time.")

with curves:
    prevalence = next(iter(results.values()))["test"]["prevalence"]
    left, right = st.columns(2)
    with left:
        charts.curve(results, "fpr", "tpr", "roc_auc", "ROC curves (test)", None)
    with right:
        charts.curve(results, "recall", "precision", "pr_auc", "Precision-recall curves (test)", prevalence)
    st.subheader("Confusion matrices (test)")
    columns = st.columns(3)
    for i, (name, r) in enumerate(results.items()):
        with columns[i % 3]:
            charts.confusion(r["test"]["confusion_matrix"], MODEL_LABELS[name])
    chosen = st.selectbox("Classification report", list(results), index=len(results) - 1,
                          format_func=MODEL_LABELS.get)
    rep = results[chosen]["test"]["classification_report"]
    table(pd.DataFrame([{"Class": k, **v} for k, v in rep.items() if isinstance(v, dict)]))

with behaviour:
    imp = report("feature_importance.json")
    if imp:
        left, right = st.columns(2)
        for column, key, title in ((left, "total_gain_share", "XGBoost importance (share of gain)"),
                                   (right, "mean_abs_shap", "Mean absolute SHAP (log-odds)")):
            top = sorted(imp[key].items(), key=lambda kv: -kv[1])[:15]
            with column:
                charts.bar({FEATURE_DESCRIPTIONS.get(k, k): v for k, v in top}, title, horizontal=True, height=520)
        image = PATHS.figures / "shap_summary.png"
        if image.is_file():
            with st.container(border=True):
                st.markdown("**SHAP summary on held-out reviews**")
                st.image(str(image), width=760)
        st.caption("Importance shows what the model relies on, including collection artefacts. It is not causal.")
    terms = report("tfidf_terms.json")
    if terms:
        with st.expander("Terms weighted most by the TF-IDF logistic regression"):
            left, right = st.columns(2)
            for column, key, title in ((left, "toward_suspicious", "Toward suspicious"),
                                       (right, "toward_non_suspicious", "Toward non-suspicious")):
                with column:
                    table(pd.DataFrame(terms[key], columns=[title, "Weight"]))

with ablation:
    ab = report("ablation.csv")
    if ab is not None:
        for group, sub in ab.groupby("group", sort=False):
            st.subheader(group)
            charts.bar(dict(zip(sub.variant, sub.test_roc_auc)), f"{group}: test ROC-AUC", horizontal=True)
            table(sub[["variant", "val_roc_auc", "test_roc_auc", "test_pr_auc", "test_macro_f1",
                       "test_balanced_accuracy"]])

with robust:
    comparison = report("split_comparison.json")
    if comparison:
        st.subheader("Alternative validation designs (exploratory)")
        rows = [{"Split": e["split"], "Model": MODEL_LABELS[m], "ROC-AUC": r["roc_auc"], "PR-AUC": r["pr_auc"],
                 "Macro-F1": r["macro_f1"], "Test share suspicious": e["parts"]["test"]["suspicious_share"],
                 "Test rows": e["parts"]["test"]["rows"]}
                for e in comparison if "results" in e for m, r in e["results"].items()]
        table(pd.DataFrame(rows))
        for e in comparison:
            st.markdown(f"**{e['split']}**: {e['description']} _Limitation:_ {e['limitation']}"
                        + (f" Not run: {e['error']}" if "error" in e else ""))
    checks = report("leakage_checks.json")
    if checks:
        st.subheader("Leakage checks")
        table(pd.DataFrame([{"Check": c["check"], "Result": "Passed" if c["passed"] else "FAILED"} for c in checks]))
    calib = report("calibration.json")
    if calib:
        st.subheader("Calibration (test)")
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash", color="#B8C2CF"))
        for name, c in calib.items():
            fig.add_scatter(x=c["mean_predicted"], y=c["observed"], name=MODEL_LABELS[name], mode="lines+markers",
                            line=dict(color=charts.MODEL_COLORS[name]))
        charts.show(fig, "Reliability diagram", 420)
        table(pd.DataFrame([{"Model": MODEL_LABELS[n], "Brier": c["brier"], "ECE": c["ece"],
                             "Brier of constant prediction": c["brier_constant_prevalence"]}
                            for n, c in calib.items()]))
    sweep = report("threshold_sensitivity.json")
    if sweep:
        st.subheader("Threshold sensitivity (validation)")
        import plotly.graph_objects as go

        rows = sweep["validation"]
        fig = go.Figure()
        for key, color in (("precision", COLORS["secondary"]), ("recall", COLORS["suspicious"]),
                           ("macro_f1", COLORS["primary"]), ("balanced_accuracy", COLORS["neutral"])):
            fig.add_scatter(x=[r["threshold"] for r in rows], y=[r[key] for r in rows],
                            name=key.replace("_", " "), line=dict(color=color))
        fig.add_vline(x=sweep["chosen"]["decision"], line_dash="dot")
        charts.show(fig, "Fused score by decision threshold", 400)
    bands = report("category_bands.json")
    if bands:
        st.subheader("What each category contained")
        table(pd.DataFrame([{"Set": part, "Category": c, "Reviews": v["n"],
                             "Share labelled suspicious": v["suspicious_share"]}
                            for part, b in bands.items() for c, v in b.items()]))

with design:
    architecture.render()
    split = report("primary_split.json")
    if split:
        st.subheader("Primary split")
        table(pd.DataFrame([{"Part": k, **v} for k, v in split["parts"].items()]))
