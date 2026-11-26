"""Evaluation stage: held-out metrics, ablation, alternative splits, leakage checks,
calibration, threshold sensitivity, explainability and the experiment report."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from configs.settings import MODEL_LABELS
from src.evaluation import metrics as M
from src.evaluation import plots, validation as splits
from src.features.behavioural_features import (DATE_FEATURES, FEATURE_NAMES,
                                               FORBIDDEN_FEATURE_SOURCES, PRODUCT_FEATURES,
                                               REVIEWER_FEATURES, YEAR_FEATURE, HistoryStore, build_features)
from src.models import baseline, xgboost_model
from src.models.fusion import FusionModel
from utils.helpers import get_logger, load_json, md_table, save_json

log = get_logger()
ORDER = ["tfidf_logreg", "tfidf_svm", "random_forest", "xgboost", "bilstm", "fusion"]
SUMMARY = ["precision", "recall", "f1", "macro_f1", "balanced_accuracy", "mcc", "roc_auc", "pr_auc",
           "pr_auc_non_suspicious"]


def _evaluate_scores(y_val, s_val, y_test, s_test, cfg, probability=True) -> dict:
    t = M.choose_thresholds(y_val, s_val, cfg.recall_floor_low, cfg.specificity_floor_high)["decision"]
    return {"validation": M.compute_metrics(y_val, s_val, t, probability),
            "test": M.compute_metrics(y_test, s_test, t, probability)}


def evaluate(paths, cfg, full_splits: bool = False) -> None:
    from src.pipeline import PRIMARY, _fit_bilstm, _fit_xgb, load_prepared

    paths.ensure()
    data, texts = load_prepared(paths)
    pred = pd.read_csv(paths.processed / "predictions_primary.csv.gz")
    thresholds = load_json(paths.models / "fusion" / "thresholds.json")
    status = load_json(paths.metrics / "training_status.json")
    val, test = pred[pred.split == "val"], pred[pred.split == "test"]
    split = splits.make_split(data, PRIMARY, cfg)
    if not np.array_equal(pred["row"].to_numpy(), np.concatenate([split["val"], split["test"]])):
        raise RuntimeError("Saved predictions do not match the current split; rerun training.")

    # 1-4. model comparison on the primary split
    results = {}
    for name in ORDER:
        if name not in pred:
            continue
        probability = name != "tfidf_svm"
        r = _evaluate_scores(val.label, val[name], test.label, test[name], cfg, probability)
        r["curves"] = M.curves(test.label, test[name])
        r["test"].update(M.cluster_bootstrap(test.label, test[name], test.product_key, cfg.bootstrap, cfg.seed))
        results[name] = r
    save_json(results, paths.metrics / "model_results.json")
    pd.DataFrame([{"model": n, "set": part, **{k: r[part][k] for k in SUMMARY},
                   "n": r[part]["n"], "prevalence": r[part]["prevalence"]}
                  for n, r in results.items() for part in ("validation", "test")]
                 ).to_csv(paths.metrics / "model_comparison.csv", index=False)
    prevalence = float(test.label.mean())
    plots.roc_pr(results, prevalence, paths.figures)
    plots.confusion_matrices(results, paths.figures / "eval_confusion_matrices.png")

    # 7. calibration, 8. threshold sensitivity
    calib = {n: M.calibration_points(test.label, test[n]) for n in ("bilstm", "xgboost", "fusion") if n in pred}
    save_json({n: {**pts, "brier": results[n]["test"]["brier"], "ece": results[n]["test"]["ece"],
                   "brier_constant_prevalence": prevalence * (1 - prevalence)} for n, pts in calib.items()},
              paths.metrics / "calibration.json")
    if calib:
        plots.calibration(calib, paths.figures / "eval_calibration.png")
    if "fusion" in pred:
        sweep = {"validation": M.threshold_sweep(val.label, val.fusion),
                 "test_for_reference_only": M.threshold_sweep(test.label, test.fusion),
                 "chosen": thresholds["fusion"]}
        save_json(sweep, paths.metrics / "threshold_sensitivity.json")
        plots.threshold_curves(sweep["validation"], thresholds["fusion"]["decision"],
                               paths.figures / "eval_thresholds.png")
        bands = {}
        for part, frame in (("validation", val), ("test", test)):
            t = thresholds["fusion"]
            cat = np.where(frame.fusion >= t["high"], "Higher Suspicion",
                           np.where(frame.fusion < t["low"], "Lower Suspicion", "Moderate Suspicion"))
            bands[part] = {c: {"n": int((cat == c).sum()),
                               "suspicious_share": float(frame.label[cat == c].mean()) if (cat == c).any() else None}
                           for c in ("Lower Suspicion", "Moderate Suspicion", "Higher Suspicion")}
        save_json(bands, paths.metrics / "category_bands.json")

    # 5. ablation study
    log.info("Ablation study")
    y = data["label"].to_numpy()
    tr, va, te = split["train"], split["val"], split["test"]
    drop = lambda *groups: [f for f in FEATURE_NAMES if not any(f in g for g in groups)]
    variants = {
        "All behavioural features": FEATURE_NAMES,
        "Without reviewer history": drop(REVIEWER_FEATURES),
        "Without product history": drop(PRODUCT_FEATURES),
        "Content and date only (no history)": drop(REVIEWER_FEATURES, PRODUCT_FEATURES),
        "History only": [*PRODUCT_FEATURES, *REVIEWER_FEATURES],
        "Without star rating": drop(["review_rating", "product_rating_gap", "reviewer_rating_gap"]),
        "Without helpful votes and photos": drop(["helpful_votes_log", "photo_count"]),
        "Without date features": drop(DATE_FEATURES),
        "With review year added": [*FEATURE_NAMES, YEAR_FEATURE],
    }
    ablation = []
    for label, cols in variants.items():
        booster, _ = _fit_xgb(data, tr, cfg, cols)
        r = _evaluate_scores(y[va], xgboost_model.predict_proba(booster, data.iloc[va]),
                             y[te], xgboost_model.predict_proba(booster, data.iloc[te]), cfg)
        ablation.append({"group": "XGBoost features", "variant": label, "n_features": len(cols),
                         **{f"val_{k}": r["validation"][k] for k in SUMMARY},
                         **{f"test_{k}": r["test"][k] for k in SUMMARY}})
    if "fusion" in pred:
        combos = {"Text only (BiLSTM)": (val.bilstm, test.bilstm),
                  "Behaviour only (XGBoost)": (val.xgboost, test.xgboost),
                  "Simple average": ((val.bilstm + val.xgboost) / 2, (test.bilstm + test.xgboost) / 2),
                  "Logistic regression fusion": (val.fusion, test.fusion)}
        for label, (a, b) in combos.items():
            r = _evaluate_scores(val.label, a, test.label, b, cfg)
            ablation.append({"group": "Fusion", "variant": label, "n_features": None,
                             **{f"val_{k}": r["validation"][k] for k in SUMMARY},
                             **{f"test_{k}": r["test"][k] for k in SUMMARY}})
    pd.DataFrame(ablation).to_csv(paths.metrics / "ablation.csv", index=False)

    # group-aware / temporal experiments
    comparison = []
    for name, (description, limitation) in splits.SPLIT_DESCRIPTIONS.items():
        entry = {"split": name, "description": description, "limitation": limitation}
        try:
            s = splits.make_split(data, name, cfg)
            entry["parts"] = splits.describe_split(data, s)
            entry["overlap"] = splits.overlap_report(data, s)
            if name == PRIMARY:
                entry["results"] = {m: {k: r["test"][k] for k in SUMMARY} for m, r in results.items()}
            else:
                log.info("Split experiment: %s", name)
                a, b, c = s["train"], s["val"], s["test"]
                fit, hold = splits.inner_split(data, a, cfg)
                out = {}
                model, _ = baseline.train_tfidf("tfidf_logreg", [texts[i] for i in fit], y[fit],
                                                [texts[i] for i in hold], y[hold], cfg)
                out["tfidf_logreg"] = (baseline.scores(model, [texts[i] for i in b]),
                                       baseline.scores(model, [texts[i] for i in c]))
                booster, _ = _fit_xgb(data, a, cfg)
                out["xgboost"] = (xgboost_model.predict_proba(booster, data.iloc[b]),
                                  xgboost_model.predict_proba(booster, data.iloc[c]))
                if full_splits:
                    from src.models import bilstm

                    net, vocab, _ = _fit_bilstm(data, texts, a, cfg, f" [{name}]")
                    out["bilstm"] = tuple(bilstm.predict_proba(net, vocab.encode([texts[i] for i in rows]))
                                          for rows in (b, c))
                    oof = pd.DataFrame(index=a, columns=["t", "b"], dtype=float)
                    for f_fit, f_out in splits.oof_folds(data, a, cfg):
                        bst, _ = _fit_xgb(data, f_fit, cfg)
                        n2, v2, _ = _fit_bilstm(data, texts, f_fit, cfg, f" [{name} oof]")
                        oof.loc[f_out, "b"] = xgboost_model.predict_proba(bst, data.iloc[f_out])
                        oof.loc[f_out, "t"] = bilstm.predict_proba(n2, v2.encode([texts[i] for i in f_out]))
                    fm = FusionModel.fit(oof.t, oof.b, y[a])
                    out["fusion"] = tuple(fm.predict_proba(out["bilstm"][k], out["xgboost"][k]) for k in (0, 1))
                entry["results"] = {m: {k: v for k, v in _evaluate_scores(y[b], sv, y[c], st, cfg)["test"].items()
                                        if k in SUMMARY} for m, (sv, st) in out.items()}
        except ValueError as exc:
            entry["error"] = str(exc)
        comparison.append(entry)
    save_json(comparison, paths.metrics / "split_comparison.json")

    # 6. leakage checks
    save_json(leakage_checks(paths, data, split, cfg), paths.metrics / "leakage_checks.json")
    explain_global(paths, data, split, cfg)
    if "fusion" in pred:
        save_json(availability_scenarios(paths, data, texts, split, cfg), paths.metrics / "input_availability.json")
    if (paths.metrics / "bilstm_history.json").is_file():
        plots.history_curves(load_json(paths.metrics / "bilstm_history.json"),
                             paths.figures / "bilstm_training.png")
    write_report(paths, status)
    log.info("Evaluation complete")


def leakage_checks(paths, data, split, cfg) -> list[dict]:
    from src.pipeline import _fit_xgb

    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    cfg_xgb = load_json(paths.models / "xgboost" / "config.json")
    bad = sorted(set(cfg_xgb["features"]) & set(FORBIDDEN_FEATURE_SOURCES))
    add("No target-source or identifier column is a model feature", not bad, f"offending: {bad}")
    overlap = splits.overlap_report(data, split)
    total = sum(v for pair in overlap.values() for v in pair.values())
    add("Primary split shares no review, product, reviewer or text", total == 0, overlap)
    folds = load_json(paths.metrics / "oof_folds.json") if (paths.metrics / "oof_folds.json").is_file() else None
    if folds:
        shared = sum(f["shared_reviewers"] + f["shared_products"] for f in folds["folds"])
        add("Fusion training predictions come from models that never saw the row, product or reviewer",
            shared == 0 and folds["oof_rows"] == len(split["train"]), folds)
    # history must not change when all later reviews are deleted
    clean = pd.read_parquet(paths.processed / "clean_reviews.parquet")
    cutoff = clean["review_date"].quantile(0.6)
    past = clean[clean["review_date"] <= cutoff]
    sample = past.sample(min(2000, len(past)), random_state=cfg.seed)
    a = build_features(sample, HistoryStore.from_reviews(clean))
    b = build_features(sample, HistoryStore.from_reviews(past))
    add("History features unchanged after removing all future reviews",
        np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True, rtol=1e-4),
        f"{len(sample)} reviews dated up to {str(cutoff)[:10]}")
    # shuffled labels must give chance performance
    shuffled = data.copy()
    rng = np.random.default_rng(cfg.seed)
    shuffled["label"] = rng.permutation(shuffled["label"].to_numpy())
    booster, _ = _fit_xgb(shuffled, split["train"], cfg, grid=cfg.xgb_grid[:1])
    te = split["test"]
    auc = roc_auc_score(data["label"].iloc[te], xgboost_model.predict_proba(booster, data.iloc[te]))
    add("XGBoost trained on permuted labels is near chance on test (ROC-AUC 0.40-0.60)",
        0.4 <= auc <= 0.6, f"ROC-AUC {auc:.3f}")
    single = {}
    for f in FEATURE_NAMES:
        v = data[f].iloc[te]
        known = v.notna()
        if known.sum() > 20 and data["label"].iloc[te][known].nunique() == 2:
            s = roc_auc_score(data["label"].iloc[te][known], v[known])
            single[f] = float(max(s, 1 - s))
    top = dict(sorted(single.items(), key=lambda kv: -kv[1])[:6])
    add("No single behavioural feature nearly reproduces the label (AUC < 0.95)",
        all(v < 0.95 for v in single.values()), top)
    return checks


def availability_scenarios(paths, data, texts, split, cfg) -> list[dict]:
    """How the *deployed* models perform when the app receives less information. Nothing is
    retrained; the validation-chosen threshold is kept fixed, as it is in the app."""
    from src.models import bilstm

    booster, _ = xgboost_model.load_model(paths.models / "xgboost")
    net, vocab, _ = bilstm.load_model(paths.models / "bilstm")
    fusion = FusionModel.load(paths.models / "fusion" / "fusion.json")
    decision = load_json(paths.models / "fusion" / "thresholds.json")["fusion"]
    te = split["test"]
    y = data["label"].to_numpy()[te]
    p_text = bilstm.predict_proba(net, vocab.encode([texts[i] for i in te]))
    history = [*PRODUCT_FEATURES, *REVIEWER_FEATURES]
    scenarios = {
        "All information (as evaluated)": [],
        "No reviewer history": list(REVIEWER_FEATURES),
        "No product history": list(PRODUCT_FEATURES),
        "No history (typical single review without identifiers)": history,
        "Only text and star rating": [*history, *DATE_FEATURES, "helpful_votes_log", "photo_count"],
    }
    out = []
    for name, hidden in scenarios.items():
        X = data.iloc[te][FEATURE_NAMES].copy()
        X[hidden] = np.nan
        p = fusion.predict_proba(p_text, xgboost_model.predict_proba(booster, X))
        m = M.compute_metrics(y, p, decision["decision"])
        out.append({"scenario": name, **{k: m[k] for k in SUMMARY}, "ece": m["ece"],
                    "higher_band_share": float(np.mean(p >= decision["high"])),
                    "higher_band_precision": float(y[p >= decision["high"]].mean())
                    if np.any(p >= decision["high"]) else None,
                    "flagged_share_of_non_suspicious": float(np.mean(p[y == 0] >= decision["decision"]))})
    return out


def explain_global(paths, data, split, cfg) -> None:
    booster, _ = xgboost_model.load_model(paths.models / "xgboost")
    gain = xgboost_model.gain_importance(booster)
    te = split["test"]
    rows = np.random.default_rng(cfg.seed).choice(te, min(cfg.shap_sample, len(te)), replace=False)
    X = data.iloc[rows][booster.feature_names]
    values, _ = xgboost_model.contributions(booster, X)
    mean_abs = dict(zip(booster.feature_names, np.abs(values).mean(0).tolist()))
    save_json({"total_gain_share": gain, "mean_abs_shap": mean_abs, "shap_rows": len(rows),
               "note": "SHAP values are exact TreeSHAP contributions in log-odds on held-out rows."},
              paths.metrics / "feature_importance.json")
    plots.importance(gain, "XGBoost importance (share of total gain)", paths.figures / "xgb_gain_importance.png")
    try:
        import shap

        shap.summary_plot(values, X, show=False, max_display=18)
        plots.save(plots.plt.gcf(), paths.figures / "shap_summary.png")
    except Exception as exc:  # plot is optional; numbers above are already saved
        log.warning("SHAP summary plot not produced: %s", exc)
        plots.importance(mean_abs, "Mean |SHAP| (log-odds)", paths.figures / "shap_summary.png")
    model_path = paths.models / "baselines" / "tfidf_logreg.joblib"
    if model_path.is_file():
        import joblib

        pipe = joblib.load(model_path)
        names, coef = pipe["tfidf"].get_feature_names_out(), pipe["model"].coef_[0]
        order = np.argsort(coef)
        save_json({"toward_suspicious": [[names[i], float(coef[i])] for i in order[::-1][:30]],
                   "toward_non_suspicious": [[names[i], float(coef[i])] for i in order[:30]]},
                  paths.metrics / "tfidf_terms.json")


def _f(v):
    return "n/a" if v is None else f"{v:.3f}"


def write_report(paths, status) -> None:
    results = load_json(paths.metrics / "model_results.json")
    primary = load_json(paths.metrics / "primary_split.json")
    comparison = load_json(paths.metrics / "split_comparison.json")
    ablation = pd.read_csv(paths.metrics / "ablation.csv")
    checks = load_json(paths.metrics / "leakage_checks.json")
    fingerprint = load_json(paths.processed / "data_fingerprint.json")
    cols = ["precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc", "pr_auc",
            "pr_auc_non_suspicious"]
    head = ["Model", "Precision", "Recall", "F1", "Macro-F1", "Bal. acc.", "ROC-AUC", "PR-AUC",
            "PR-AUC (non-susp.)"]
    table = lambda part: md_table([[MODEL_LABELS[n], *[_f(r[part][c]) for c in cols]] for n, r in results.items()], head)
    L = ["# Experiment report", ""]
    if fingerprint["synthetic"]:
        L += ["> **SYNTHETIC TEST DATA. These numbers say nothing about real reviews.**", ""]
    L += [f"Generated from `{fingerprint['source']}` ({fingerprint['rows']:,} rows, "
          f"{fingerprint['labelled_rows']:,} labelled). Metrics treat *likely suspicious* as the positive class. "
          "Labels are evidence-derived, not ground truth.", "",
          "## Training status", md_table([[MODEL_LABELS.get(k, k), v["status"], v.get("seconds", v.get("error"))]
                                          for k, v in status.items()], ["Model", "Status", "Seconds / error"]), "",
          "## Primary split (product-, reviewer- and text-disjoint)",
          md_table([[k, f"{v['rows']:,}", f"{v['suspicious']:,}", f"{v['non_suspicious']:,}",
                     f"{v['suspicious_share']:.1%}"] for k, v in primary["parts"].items()],
                   ["Part", "Rows", "Suspicious", "Non-suspicious", "Suspicious share"]), "",
          "## Validation results (used to choose thresholds; optimistic for threshold metrics)",
          table("validation"), "",
          "## Held-out test results", table("test"), "",
          "95% intervals (bootstrap over test products):", "",
          md_table([[MODEL_LABELS[n], *["n/a" if r["test"][k] is None else
                    f"{r['test'][k][0]:.3f} - {r['test'][k][1]:.3f}" for k in ("roc_auc_ci95", "pr_auc_ci95")]]
                    for n, r in results.items()], ["Model", "ROC-AUC", "PR-AUC"]), "",
          f"A model that flags everything would have precision and PR-AUC of about "
          f"{next(iter(results.values()))['test']['prevalence']:.3f} on test.", "",
          "![](figures/eval_roc_curves.png)", "![](figures/eval_pr_curves.png)",
          "![](figures/eval_confusion_matrices.png)", "",
          "## Ablation study", md_table(
              [[r.group, r.variant, _f(r.val_roc_auc), _f(r.test_roc_auc), _f(r.test_pr_auc),
                _f(r.test_macro_f1)] for r in ablation.itertuples()],
              ["Group", "Variant", "Val ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "Test macro-F1"]), "",
          "## Exploratory: alternative splits (test portion of each)"]
    for e in comparison:
        L += ["", f"### {e['split']}", e["description"], f"*Limitation:* {e['limitation']}", ""]
        if "error" in e:
            L.append(f"Not run: {e['error']}")
            continue
        L += [md_table([[k, f"{v['rows']:,}", f"{v['suspicious_share']:.1%}", v["date_min"], v["date_max"]]
                        for k, v in e["parts"].items()], ["Part", "Rows", "Suspicious share", "From", "To"]), "",
              md_table([[MODEL_LABELS[m], _f(r["roc_auc"]), _f(r["pr_auc"]), _f(r["macro_f1"])]
                        for m, r in e["results"].items()], ["Model", "ROC-AUC", "PR-AUC", "Macro-F1"])]
    if (paths.metrics / "input_availability.json").is_file():
        scen = load_json(paths.metrics / "input_availability.json")
        L += ["", "## Deployed hybrid model with missing inputs (held-out test)",
              "Same models and threshold; inputs hidden at prediction time.", "",
              md_table([[s["scenario"], _f(s["roc_auc"]), _f(s["precision"]), _f(s["recall"]), _f(s["macro_f1"]),
                         _f(s["flagged_share_of_non_suspicious"]), _f(s["ece"])] for s in scen],
                       ["Scenario", "ROC-AUC", "Precision", "Recall", "Macro-F1",
                        "Non-suspicious wrongly flagged", "ECE"])]
    L += ["", "## Leakage checks",
          md_table([[c["check"], "passed" if c["passed"] else "**FAILED**"] for c in checks], ["Check", "Result"]), "",
          "Passing checks rules out these specific mechanisms only. It does not remove confounding built into "
          "the labels (product flag, reviewer activity, collection period).", "",
          "## Calibration and thresholds",
          "See `metrics/calibration.json`, `metrics/threshold_sensitivity.json`, `metrics/category_bands.json`.", "",
          "![](figures/eval_calibration.png)", "![](figures/eval_thresholds.png)", "",
          "## Explainability", "![](figures/xgb_gain_importance.png)", "![](figures/shap_summary.png)", "",
          "## BiLSTM training", "![](figures/bilstm_training.png)"]
    (paths.reports / "experiment_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
