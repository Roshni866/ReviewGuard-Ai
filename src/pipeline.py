"""End-to-end experiment pipeline.

    python -m src.pipeline all                 # prepare -> train -> evaluate
    python -m src.pipeline prepare|train|evaluate
"""
from __future__ import annotations

import argparse
import datetime as dt
import platform
import time
import traceback
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from configs.settings import TrainConfig, find_dataset, get_paths
from src.data.cleaning import clean_reviews
from src.data.eda import run_eda
from src.data.labeling import audit_labels, build_labels, load_rules, write_audit_report
from src.data.loader import load_reviews
from src.data.validation import validate_schema, verify_statistics
from src.evaluation import validation as splits
from src.evaluation.metrics import choose_thresholds
from src.features.behavioural_features import (FEATURE_NAMES, HistoryStore, build_features,
                                               hash_id, mask_history)
from src.features.text_features import combine_columns
from src.models import baseline, bilstm, xgboost_model
from src.models.fusion import FusionModel
from utils.helpers import get_logger, load_json, save_json, set_seed, sha256_file

log = get_logger()
PRIMARY = "product_reviewer_disjoint"


# ------------------------------------------------------------------ prepare
def prepare(paths, data_path, synthetic: bool) -> None:
    paths.ensure()
    path = find_dataset(data_path)
    log.info("Loading %s", path)
    raw = load_reviews(path)
    schema = validate_schema(raw)
    verification = verify_statistics(raw)
    clean, clean_log = clean_reviews(raw)
    labels = build_labels(clean)
    rules = load_rules()
    audit = audit_labels(clean, rules)
    save_json(audit, paths.metrics / "label_audit.json")
    write_audit_report(audit, paths.reports / "label_audit_report.md", rules)
    log.info("Labels: %s", audit["primary"])
    summary = run_eda(raw, clean, labels, clean_log, verification, paths.reports)
    summary["schema"] = schema
    save_json(summary, paths.metrics / "eda_summary.json")
    del raw

    store = HistoryStore.from_reviews(clean)
    features = build_features(clean, store, include_year=True)
    keep = (labels >= 0) & ~clean["empty_text"]
    data = clean.loc[keep, ["review_id", "asin", "reviewer_id", "review_title", "review_text",
                            "review_date"]].copy()
    data["label"] = labels[keep].astype("int8")
    data["text_key"] = splits.text_key(data["review_title"], data["review_text"])
    data = pd.concat([data, features.loc[keep]], axis=1).reset_index(drop=True)
    data.to_parquet(paths.processed / "labelled_reviews.parquet", index=False)
    clean.assign(label=labels).to_parquet(paths.processed / "clean_reviews.parquet", index=False)
    store.save(paths.processed / "history_store.csv.gz")
    products = clean.loc[clean["product_title"].fillna("") != "", ["product_title", "asin"]]
    products = pd.DataFrame({"title_key": products["product_title"].str.casefold(),
                             "product_key": products["asin"].map(hash_id)}).drop_duplicates()
    products = products[~products["title_key"].duplicated(keep=False)]  # ambiguous titles are not guessed
    products.to_csv(paths.processed / "product_titles.csv.gz", index=False, compression="gzip")
    save_json({"source": path.name, "sha256": sha256_file(path), "synthetic": bool(synthetic),
               "rows": summary["rows"], "labelled_rows": int(len(data))},
              paths.processed / "data_fingerprint.json")
    log.info("Prepared %d labelled reviews", len(data))


# ------------------------------------------------------------------ train
def _masked(data, rows, cfg, seed_offset, columns=FEATURE_NAMES):
    return mask_history(data[list(columns)].iloc[rows], cfg.history_mask_rate, cfg.seed + seed_offset)


def _fit_xgb(data, rows, cfg, columns=FEATURE_NAMES, grid=None):
    fit, hold = splits.inner_split(data, rows, cfg)
    y = data["label"].to_numpy()
    return xgboost_model.train_xgboost(_masked(data, fit, cfg, 11, columns), y[fit],
                                       _masked(data, hold, cfg, 12, columns), y[hold], cfg, grid)


def _fit_bilstm(data, texts, rows, cfg, tag):
    fit, hold = splits.inner_split(data, rows, cfg)
    y = data["label"].to_numpy()
    return bilstm.train_bilstm([texts[i] for i in fit], y[fit], [texts[i] for i in hold], y[hold], cfg, tag)


def load_prepared(paths):
    data = pd.read_parquet(paths.processed / "labelled_reviews.parquet")
    texts = combine_columns(data["review_title"], data["review_text"])
    return data, texts


def train(paths, cfg: TrainConfig) -> None:
    paths.ensure()
    set_seed(cfg.seed)
    data, texts = load_prepared(paths)
    y = data["label"].to_numpy()
    split = splits.make_split(data, PRIMARY, cfg)
    tr, va, te = split["train"], split["val"], split["test"]
    description = splits.describe_split(data, split)
    log.info("Primary split: %s", {k: v["rows"] for k, v in description.items()})
    save_json({"name": PRIMARY, "parts": description, "overlap": splits.overlap_report(data, split)},
              paths.metrics / "primary_split.json")
    fit, hold = splits.inner_split(data, tr, cfg)
    status: dict = {}
    scores: dict = {}
    eval_rows = np.concatenate([va, te])

    def run(name, fn):
        started = time.time()
        try:
            fn()
            status[name] = {"status": "trained", "seconds": round(time.time() - started, 1)}
            log.info("%s trained in %.0fs", name, time.time() - started)
        except Exception as exc:  # report failures honestly, continue with other models
            status[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            log.error("%s FAILED\n%s", name, traceback.format_exc())

    for name in ("tfidf_logreg", "tfidf_svm"):
        def fn(name=name):
            model, info = baseline.train_tfidf(name, [texts[i] for i in fit], y[fit],
                                               [texts[i] for i in hold], y[hold], cfg)
            joblib.dump(model, paths.models / "baselines" / f"{name}.joblib", compress=3)
            save_json(info, paths.models / "baselines" / f"{name}.json")
            scores[name] = baseline.scores(model, [texts[i] for i in eval_rows])
        run(name, fn)

    def fn_rf():
        model, info = baseline.train_random_forest(_masked(data, fit, cfg, 11), y[fit],
                                                   _masked(data, hold, cfg, 12), y[hold], cfg)
        joblib.dump(model, paths.models / "baselines" / "random_forest.joblib", compress=3)
        save_json(info, paths.models / "baselines" / "random_forest.json")
        scores["random_forest"] = baseline.scores(model, data[FEATURE_NAMES].iloc[eval_rows])
    run("random_forest", fn_rf)

    def fn_xgb():
        booster, info = _fit_xgb(data, tr, cfg)
        xgboost_model.save_model(booster, info, paths.models / "xgboost")
        scores["xgboost"] = xgboost_model.predict_proba(booster, data.iloc[eval_rows])
    run("xgboost", fn_xgb)

    def fn_lstm():
        model, vocab, info = _fit_bilstm(data, texts, tr, cfg, " [final]")
        bilstm.save_model(model, vocab, info, paths.models / "bilstm")
        scores["bilstm"] = bilstm.predict_proba(model, vocab.encode([texts[i] for i in eval_rows]))
    run("bilstm", fn_lstm)

    def fn_fusion():
        missing = [m for m in ("bilstm", "xgboost") if m not in scores]
        if missing:
            raise RuntimeError(f"Base model(s) unavailable: {missing}")
        oof = pd.DataFrame(index=tr, columns=["bilstm", "xgboost", "fold"], dtype=float)
        fold_info = []
        for i, (f_fit, f_out) in enumerate(splits.oof_folds(data, tr, cfg)):
            booster, _ = _fit_xgb(data, f_fit, cfg)
            oof.loc[f_out, "xgboost"] = xgboost_model.predict_proba(booster, data.iloc[f_out])
            model, vocab, info = _fit_bilstm(data, texts, f_fit, cfg, f" [fold {i + 1}]")
            oof.loc[f_out, "bilstm"] = bilstm.predict_proba(model, vocab.encode([texts[j] for j in f_out]))
            oof.loc[f_out, "fold"] = i
            fold_info.append({"fold": i, "fit_rows": len(f_fit), "predict_rows": len(f_out),
                              "shared_reviewers": len(set(data.reviewer_id.iloc[f_fit]) & set(data.reviewer_id.iloc[f_out])),
                              "shared_products": len(set(data.asin.iloc[f_fit]) & set(data.asin.iloc[f_out])),
                              "bilstm_best_epoch": info["best_epoch"]})
        fusion = FusionModel.fit(oof["bilstm"], oof["xgboost"], y[tr])
        fusion.save(paths.models / "fusion" / "fusion.json")
        save_json({"folds": fold_info, "oof_rows": len(oof)}, paths.metrics / "oof_folds.json")
        oof.assign(label=y[tr]).to_csv(paths.processed / "oof_predictions.csv.gz", index=False)
        scores["fusion"] = fusion.predict_proba(scores["bilstm"], scores["xgboost"])
    run("fusion", fn_fusion)

    predictions = pd.DataFrame({"row": eval_rows, "split": ["val"] * len(va) + ["test"] * len(te),
                                "label": y[eval_rows], "product_key": data["asin"].iloc[eval_rows].map(hash_id).to_numpy(),
                                **scores})
    predictions.to_csv(paths.processed / "predictions_primary.csv.gz", index=False)
    thresholds = {}
    for name, s in scores.items():
        thresholds[name] = choose_thresholds(y[va], s[: len(va)], cfg.recall_floor_low, cfg.specificity_floor_high)
    save_json(thresholds, paths.models / "fusion" / "thresholds.json")
    save_json(status, paths.metrics / "training_status.json")
    if "bilstm" in scores:
        save_json(load_json(paths.models / "bilstm" / "config.json")["history"],
                  paths.metrics / "bilstm_history.json")
    write_manifest(paths, cfg, status)


def write_manifest(paths, cfg, status) -> None:
    import shutil

    for name in ("history_store.csv.gz", "product_titles.csv.gz"):
        shutil.copy2(paths.processed / name, paths.models / "xgboost" / name)
    required = ["bilstm/model.pt", "bilstm/vocab.json", "bilstm/config.json", "xgboost/model.json",
                "xgboost/config.json", "xgboost/history_store.csv.gz", "xgboost/product_titles.csv.gz",
                "fusion/fusion.json", "fusion/thresholds.json"]
    ready = all(status.get(m, {}).get("status") == "trained" for m in ("bilstm", "xgboost", "fusion"))
    fingerprint = load_json(paths.processed / "data_fingerprint.json")
    save_json({
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "ready": ready, "data": fingerprint, "label_rules_version": load_rules()["version"],
        "label_rule": load_rules()["primary_rule"], "primary_split": PRIMARY, "config": cfg.to_dict(),
        "versions": {"python": platform.python_version(), **{p: version(p) for p in
                     ("numpy", "pandas", "scikit-learn", "torch", "xgboost")}},
        "files": {f: sha256_file(paths.models / f) for f in required if (paths.models / f).is_file()},
        "required_files": required,
    }, paths.models / "manifest.json")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "train", "evaluate", "all"])
    parser.add_argument("--data", help="CSV or ZIP path (default: data/raw or REVIEWGUARD_DATA)")
    parser.add_argument("--output-root", help="Where data/, models/ and reports/ are written")
    parser.add_argument("--quick", action="store_true", help="Tiny settings for smoke tests only")
    parser.add_argument("--synthetic", action="store_true", help="Mark outputs as synthetic test data")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--max-train-rows", type=int, help="Cap BiLSTM training rows on slow hardware")
    parser.add_argument("--full-splits", action="store_true",
                        help="Also train BiLSTM + fusion on every alternative split (slow)")
    args = parser.parse_args(argv)
    cfg = TrainConfig.quick() if args.quick else TrainConfig()
    if args.max_epochs:
        cfg.max_epochs = args.max_epochs
    cfg.max_train_rows = args.max_train_rows
    paths = get_paths(args.output_root)
    if args.stage in ("prepare", "all"):
        prepare(paths, args.data, args.synthetic)
    if args.stage in ("train", "all"):
        train(paths, cfg)
    if args.stage in ("evaluate", "all"):
        from src.evaluation.runner import evaluate

        evaluate(paths, cfg, full_splits=args.full_splits)


if __name__ == "__main__":
    main()
