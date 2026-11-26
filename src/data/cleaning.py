"""Cleaning that preserves linguistic signal (case, punctuation, emphasis)."""
from __future__ import annotations

import html
import re
import unicodedata

import numpy as np
import pandas as pd

_TAG = re.compile(r"<\s*/?\s*(br|p|div|span|b|i|a)\b[^>]*>", re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏﻿]")
_SPACE = re.compile(r"\s+")


def clean_text(value) -> str:
    """Normalise unicode and whitespace; remove markup and control characters only."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = _TAG.sub(" ", text)
    text = _CONTROL.sub("", text)
    return _SPACE.sub(" ", text).strip()


def to_flag(series: pd.Series) -> pd.Series:
    """Parse boolean-like values into nullable float: 1.0, 0.0 or NaN (unknown)."""
    mapping = {"1": 1.0, "1.0": 1.0, "true": 1.0, "yes": 1.0,
               "0": 0.0, "0.0": 0.0, "false": 0.0, "no": 0.0}
    return series.astype("string").str.strip().str.lower().map(mapping).astype("float64")


def parse_dates(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
    return out.dt.tz_localize(None).dt.normalize()


def _non_negative(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce").astype("float64")
    return out.where(out >= 0)


def clean_rating(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce").astype("float64")
    return out.where(out.between(1, 5))


FLAG_COLUMNS = ["fake_review_product", "reviewer_classified_fake", "reviewer_classified_honest",
                "reviewer_labeled_fake", "reviewer_labeled_honest", "review_is_removed_by_amazon"]


def clean_reviews(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a cleaned copy (input is not modified) and a log of every change."""
    log: dict = {"rows_in": int(len(df))}
    full_dups = int(df.duplicated().sum())
    no_id = df["review_id"].isna() if "review_id" in df else pd.Series(False, index=df.index)
    id_dups = df["review_id"].duplicated() & ~no_id
    log.update(exact_duplicate_rows=full_dups, duplicate_review_ids=int(id_dups.sum()),
               missing_review_ids=int(no_id.sum()))
    keep = ~id_dups
    wanted = [c for c in ["asin", "review_id", "reviewer_id", "review_title", "review_text",
                          "review_rating", "review_date", "product_title", "number_of_helpful",
                          "number_of_photos", "fake_review_campaign_start_date", *FLAG_COLUMNS]
              if c in df.columns]
    out = df.loc[keep, wanted].reset_index(drop=True)

    for col in ("review_title", "review_text", "product_title"):
        if col in out:
            log[f"missing_{col}"] = int(out[col].isna().sum())
            out[col] = out[col].map(clean_text)
    raw_rating = out["review_rating"]
    out["review_rating"] = clean_rating(raw_rating)
    log["invalid_ratings"] = int((out["review_rating"].isna() & raw_rating.notna()).sum())
    for col in ("review_date", "fake_review_campaign_start_date"):
        if col in out:
            raw = out[col]
            out[col] = parse_dates(raw)
            log[f"invalid_{col}"] = int((out[col].isna() & raw.notna()).sum())
    for col in ("number_of_helpful", "number_of_photos"):
        out[col] = _non_negative(out[col])
        log[f"missing_{col}"] = int(out[col].isna().sum())
    for col in FLAG_COLUMNS:
        if col in out:
            raw = out[col]
            out[col] = to_flag(raw)
            log[f"unparsed_{col}"] = int((out[col].isna() & raw.notna()).sum())
        else:
            out[col] = np.nan
    if "fake_review_campaign_start_date" not in out:
        out["fake_review_campaign_start_date"] = pd.NaT
    for col in ("asin", "reviewer_id", "review_id"):
        out[col] = out[col].astype("string").str.strip()
    out["empty_text"] = (out["review_title"] == "") & (out["review_text"] == "")
    log.update(empty_title_and_text=int(out["empty_text"].sum()), rows_out=int(len(out)))
    return out, log
