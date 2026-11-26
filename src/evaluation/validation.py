"""Splitting strategies and automated leakage checks.

All splitters take the labelled frame (RangeIndex) and return {"train","val","test"} index arrays.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.features.text_features import combine_columns

SPLIT_DESCRIPTIONS = {
    "product_reviewer_disjoint": (
        "Primary. No product, reviewer or exact review text is shared between train, validation and test.",
        "Removing overlapping reviewers discards many validation/test rows (mostly from prolific, "
        "suspicious-labelled reviewers), shifting their class balance away from the training balance."),
    "product_grouped": (
        "Whole products are held out; reviewers may recur across splits.",
        "Reviewer-level labels leak: a test reviewer's label may already have been seen in training."),
    "reviewer_grouped": (
        "Whole reviewers are held out; products may recur across splits.",
        "Product-level labels leak through product-specific vocabulary and product history."),
    "random_stratified": (
        "Rows are shuffled with class stratification.",
        "Optimistic: the same reviewers, products and near-identical texts appear on both sides."),
    "temporal": (
        "Train on the earliest reviews, validate on later ones, test on the latest.",
        "Products and reviewers recur; labels cluster in 2019-2020 and class balance drifts sharply. "
        "Labels were assigned retrospectively, so this does not simulate live deployment exactly."),
}


def text_key(titles, texts) -> list[str]:
    """Fixed-length fingerprint of normalised review text, for duplicate detection."""
    return [hashlib.sha1(c.lower().encode()).hexdigest() for c in combine_columns(titles, texts)]


def _fold_ids(y: np.ndarray, groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    fold = np.empty(len(y), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for i, (_, idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        fold[idx] = i
    return fold


def group_split(df, column: str, cfg) -> dict[str, np.ndarray]:
    fold = _fold_ids(df["label"].to_numpy(), df[column].to_numpy(dtype=str), cfg.n_split_folds, cfg.seed)
    test = fold < cfg.test_folds
    val = (fold >= cfg.test_folds) & (fold < cfg.test_folds + cfg.val_folds)
    idx = np.arange(len(df))
    return {"train": idx[~(test | val)], "val": idx[val], "test": idx[test]}


def purge(df, keep: np.ndarray, against: np.ndarray, columns: tuple[str, ...]) -> np.ndarray:
    """Drop rows of ``keep`` that share any value of ``columns`` with ``against``."""
    ok = np.ones(len(keep), dtype=bool)
    for col in columns:
        ok &= ~df[col].iloc[keep].isin(df[col].iloc[against]).to_numpy()
    return keep[ok]


def make_split(df: pd.DataFrame, name: str, cfg) -> dict[str, np.ndarray]:
    idx = np.arange(len(df))
    if name == "product_reviewer_disjoint":
        s = group_split(df, "asin", cfg)
        s["val"] = purge(df, s["val"], s["train"], ("reviewer_id", "text_key"))
        s["test"] = purge(df, s["test"], np.concatenate([s["train"], s["val"]]), ("reviewer_id", "text_key"))
    elif name == "product_grouped":
        s = group_split(df, "asin", cfg)
    elif name == "reviewer_grouped":
        s = group_split(df, "reviewer_id", cfg)
    elif name == "random_stratified":
        frac_t, frac_v = cfg.test_folds / cfg.n_split_folds, cfg.val_folds / cfg.n_split_folds
        rest, test = train_test_split(idx, test_size=frac_t, stratify=df["label"], random_state=cfg.seed)
        train, val = train_test_split(rest, test_size=frac_v / (1 - frac_t),
                                      stratify=df["label"].iloc[rest], random_state=cfg.seed)
        s = {"train": train, "val": val, "test": test}
    elif name == "temporal":
        dated = df["review_date"].dropna()
        a = dated.quantile(1 - (cfg.test_folds + cfg.val_folds) / cfg.n_split_folds)
        b = dated.quantile(1 - cfg.test_folds / cfg.n_split_folds)
        d = df["review_date"]
        s = {"train": idx[(d < a).to_numpy()], "val": idx[((d >= a) & (d < b)).to_numpy()],
             "test": idx[(d >= b).to_numpy()]}
    else:
        raise ValueError(f"Unknown split: {name}")
    for part, rows in s.items():
        if len(rows) == 0 or df["label"].iloc[rows].nunique() < 2:
            raise ValueError(f"Split '{name}' is not viable: '{part}' lacks both classes ({len(rows)} rows)")
    return {k: np.sort(v) for k, v in s.items()}


def inner_split(df, rows: np.ndarray, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Fit / early-stopping holdout inside a training set (product-grouped, reviewer-disjoint)."""
    sub = df.iloc[rows]
    fold = _fold_ids(sub["label"].to_numpy(), sub["asin"].to_numpy(dtype=str), cfg.inner_folds, cfg.seed + 1)
    fit, hold = rows[fold != 0], rows[fold == 0]
    pure = purge(df, hold, fit, ("reviewer_id", "text_key"))
    if len(pure) >= 20 and df["label"].iloc[pure].nunique() == 2:
        hold = pure
    return fit, hold


def oof_folds(df, rows: np.ndarray, cfg) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit_rows, predict_rows) pairs. Products are grouped; reviewers and texts that occur in
    the held-out fold are removed from the fit portion, so no base model has seen them."""
    sub = df.iloc[rows]
    fold = _fold_ids(sub["label"].to_numpy(), sub["asin"].to_numpy(dtype=str), cfg.oof_folds, cfg.seed + 2)
    return [(purge(df, rows[fold != i], rows[fold == i], ("reviewer_id", "text_key")), rows[fold == i])
            for i in range(cfg.oof_folds)]


def describe_split(df, split: dict) -> dict:
    out = {}
    for part, rows in split.items():
        sub = df.iloc[rows]
        out[part] = {"rows": int(len(rows)), "suspicious": int(sub["label"].sum()),
                     "non_suspicious": int((sub["label"] == 0).sum()),
                     "suspicious_share": float(sub["label"].mean()),
                     "products": int(sub["asin"].nunique()), "reviewers": int(sub["reviewer_id"].nunique()),
                     "date_min": str(sub["review_date"].min())[:10], "date_max": str(sub["review_date"].max())[:10]}
    return out


def overlap_report(df, split: dict) -> dict:
    out = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        out[f"{a}_vs_{b}"] = {c: int(len(set(df[c].iloc[split[a]]) & set(df[c].iloc[split[b]])))
                              for c in ("review_id", "asin", "reviewer_id", "text_key")}
    return out
