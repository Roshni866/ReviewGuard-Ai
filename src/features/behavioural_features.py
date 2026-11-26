"""Behavioural features. History uses only reviews dated strictly before the one scored.

The same code path serves training and inference, so definitions cannot drift apart.
Identifiers are used only to look up past activity and never become model inputs.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

CONTENT_FEATURES = {
    "review_rating": "Star rating (1-5)",
    "helpful_votes_log": "log(1 + helpful votes); accrues after posting",
    "photo_count": "Number of attached photos",
    "text_length_chars": "Characters in review text",
    "text_word_count": "Words in review text",
    "title_length_chars": "Characters in title",
    "exclamation_ratio": "Exclamation marks per character",
    "uppercase_ratio": "Share of letters that are upper-case",
}
DATE_FEATURES = {"review_month": "Month of review", "review_dayofweek": "Day of week of review"}
YEAR_FEATURE = "review_year"  # ablation only: strongly tied to when the data was collected
PRODUCT_FEATURES = {
    "product_prior_reviews": "Earlier observed reviews of the product",
    "product_prior_30d": "Product reviews in the previous 30 days",
    "product_days_since_prev": "Days since the previous product review",
    "product_prior_rating_mean": "Mean rating of earlier product reviews",
    "product_rating_gap": "Rating minus earlier product mean",
}
REVIEWER_FEATURES = {
    "reviewer_prior_reviews": "Earlier observed reviews by the reviewer",
    "reviewer_prior_30d": "Reviewer posts in the previous 30 days",
    "reviewer_days_since_prev": "Days since the reviewer's previous post",
    "reviewer_prior_rating_mean": "Mean of the reviewer's earlier ratings",
    "reviewer_prior_rating_std": "Rating spread (needs at least 2 earlier reviews)",
    "reviewer_rating_gap": "Rating minus the reviewer's earlier mean",
}
FEATURE_DESCRIPTIONS = {**CONTENT_FEATURES, **DATE_FEATURES, **PRODUCT_FEATURES, **REVIEWER_FEATURES,
                        YEAR_FEATURE: "Calendar year (ablation only)"}
FEATURE_NAMES = [*CONTENT_FEATURES, *DATE_FEATURES, *PRODUCT_FEATURES, *REVIEWER_FEATURES]
FORBIDDEN_FEATURE_SOURCES = [
    "fake_review_product", "reviewer_classified_fake", "reviewer_classified_honest",
    "reviewer_labeled_fake", "reviewer_labeled_honest", "review_is_removed_by_amazon",
    "fake_review_campaign_start_date", "asin", "reviewer_id", "review_id",
]
_DAY_SPAN = 1_000_000  # larger than any day ordinal


def hash_id(value) -> str:
    """One-way pseudonym so the saved history store holds no raw account IDs."""
    if value is None or pd.isna(value) or str(value).strip() == "":
        return ""
    return hashlib.sha256(str(value).strip().encode()).hexdigest()[:20]


def _days(dates: pd.Series) -> np.ndarray:
    d = pd.to_datetime(dates, errors="coerce")
    out = d.to_numpy().astype("datetime64[D]").astype("float64")
    out[d.isna().to_numpy()] = np.nan
    return out


class HistoryIndex:
    """Sorted per-entity activity supporting strictly-past window queries."""

    def __init__(self, keys: pd.Series, dates: pd.Series, ratings: pd.Series):
        keys = pd.Series(keys).astype("string").fillna("").to_numpy(dtype=object)
        day, rating = _days(dates), pd.to_numeric(ratings, errors="coerce").to_numpy("float64")
        valid = (keys != "") & ~np.isnan(day)
        codes, uniques = pd.factorize(keys[valid])
        self.lookup = pd.Index(uniques)
        composite = codes.astype(np.int64) * _DAY_SPAN + day[valid].astype(np.int64)
        order = np.argsort(composite, kind="stable")
        self.composite = composite[order]
        r = rating[valid][order]
        has = ~np.isnan(r)
        r0 = np.where(has, r, 0.0)
        self.n_rated = np.concatenate([[0], np.cumsum(has)])
        self.sum_r = np.concatenate([[0.0], np.cumsum(r0)])
        self.sum_r2 = np.concatenate([[0.0], np.cumsum(r0 ** 2)])

    def query(self, keys: pd.Series, dates: pd.Series) -> dict[str, np.ndarray]:
        """Statistics over events with date < query date. NaN where history is unknowable
        (no key, no date, or an entity never observed)."""
        keys = pd.Series(keys).astype("string").fillna("").to_numpy(dtype=object)
        day = _days(dates)
        codes = self.lookup.get_indexer(keys)
        ok = (codes >= 0) & ~np.isnan(day)
        out = {k: np.full(len(keys), np.nan) for k in
               ("count", "count_30d", "days_since", "rating_mean", "rating_std")}
        if not ok.any():
            return out
        base = codes[ok].astype(np.int64) * _DAY_SPAN
        d = day[ok].astype(np.int64)
        start = np.searchsorted(self.composite, base, "left")
        end = np.searchsorted(self.composite, base + d, "left")          # strictly earlier
        recent = np.searchsorted(self.composite, base + d - 30, "left")
        count = end - start
        n = self.n_rated[end] - self.n_rated[start]
        s = self.sum_r[end] - self.sum_r[start]
        s2 = self.sum_r2[end] - self.sum_r2[start]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, s / n, np.nan)
            var = np.where(n > 1, (s2 - n * mean ** 2) / (n - 1), np.nan)
        prev = np.where(count > 0, self.composite[np.maximum(end - 1, 0)] - base, 0)
        out["count"][ok] = count
        out["count_30d"][ok] = end - np.maximum(recent, start)
        out["days_since"][ok] = np.where(count > 0, d - prev, np.nan)
        out["rating_mean"][ok] = mean
        out["rating_std"][ok] = np.sqrt(np.clip(var, 0, None))
        return out


class HistoryStore:
    """Past activity (hashed IDs, dates, ratings) used to compute history features."""

    COLUMNS = ["review_key", "product_key", "reviewer_key", "review_date", "review_rating"]

    def __init__(self, events: pd.DataFrame):
        self.events = events[self.COLUMNS].reset_index(drop=True)
        self.products = HistoryIndex(events["product_key"], events["review_date"], events["review_rating"])
        self.reviewers = HistoryIndex(events["reviewer_key"], events["review_date"], events["review_rating"])

    @staticmethod
    def events_from(df: pd.DataFrame) -> pd.DataFrame:
        def col(name):
            return df[name] if name in df else pd.Series(pd.NA, index=df.index)
        return pd.DataFrame({
            "review_key": col("review_id").map(hash_id),
            "product_key": col("asin").map(hash_id),
            "reviewer_key": col("reviewer_id").map(hash_id),
            "review_date": pd.to_datetime(col("review_date"), errors="coerce"),
            "review_rating": pd.to_numeric(col("review_rating"), errors="coerce"),
        })

    @classmethod
    def from_reviews(cls, df: pd.DataFrame) -> "HistoryStore":
        return cls(cls.events_from(df))

    def extended_with(self, df: pd.DataFrame) -> "HistoryStore":
        """Add uploaded rows as context, skipping reviews the store already holds."""
        new = self.events_from(df)
        known = set(self.events["review_key"]) - {""}
        new = new[~new["review_key"].isin(known)]
        new = new[(new["review_key"] == "") | ~new["review_key"].duplicated()]
        if new.empty:
            return self
        return HistoryStore(pd.concat([self.events, new], ignore_index=True))

    def save(self, path) -> None:
        self.events.to_csv(path, index=False, compression="gzip", date_format="%Y-%m-%d")

    @classmethod
    def load(cls, path) -> "HistoryStore":
        e = pd.read_csv(path, dtype={"review_key": str, "product_key": str, "reviewer_key": str},
                        keep_default_na=False, na_values={"review_date": [""], "review_rating": [""]})
        e["review_date"] = pd.to_datetime(e["review_date"], errors="coerce")
        return cls(e)


def build_features(df: pd.DataFrame, history: HistoryStore | None,
                   include_year: bool = False) -> pd.DataFrame:
    """Feature matrix in a fixed column order. Missing information stays NaN."""
    def col(name, default=np.nan):
        return df[name] if name in df else pd.Series(default, index=df.index)

    text = col("review_text", "").fillna("").astype(str)
    title = col("review_title", "").fillna("").astype(str)
    date = pd.to_datetime(col("review_date"), errors="coerce")
    rating = pd.to_numeric(col("review_rating"), errors="coerce").astype("float64")
    helpful = pd.to_numeric(col("number_of_helpful"), errors="coerce").astype("float64")
    photos = pd.to_numeric(col("number_of_photos"), errors="coerce").astype("float64")
    length = text.str.len()
    letters = text.str.count(r"[A-Za-z]")
    f = pd.DataFrame(index=df.index)
    f["review_rating"] = rating.where(rating.between(1, 5))
    f["helpful_votes_log"] = np.log1p(helpful.where(helpful >= 0))
    f["photo_count"] = photos.where(photos >= 0)
    f["text_length_chars"] = length
    f["text_word_count"] = text.str.count(r"\S+")
    f["title_length_chars"] = title.str.len()
    f["exclamation_ratio"] = text.str.count("!") / length.replace(0, np.nan)
    f["uppercase_ratio"] = text.str.count(r"[A-Z]") / letters.replace(0, np.nan)
    f["review_month"] = date.dt.month
    f["review_dayofweek"] = date.dt.dayofweek

    n = len(df)
    empty = {k: np.full(n, np.nan) for k in ("count", "count_30d", "days_since", "rating_mean", "rating_std")}
    prod = rev = empty
    if history is not None:
        product_keys = col("asin", "").map(hash_id)
        if "product_key" in df:  # already-resolved pseudonym (product matched by title)
            resolved = df["product_key"].fillna("")
            product_keys = product_keys.where(product_keys != "", resolved)
        prod = history.products.query(product_keys, date)
        rev = history.reviewers.query(col("reviewer_id", "").map(hash_id), date)
    f["product_prior_reviews"] = prod["count"]
    f["product_prior_30d"] = prod["count_30d"]
    f["product_days_since_prev"] = prod["days_since"]
    f["product_prior_rating_mean"] = prod["rating_mean"]
    f["product_rating_gap"] = f["review_rating"] - prod["rating_mean"]
    f["reviewer_prior_reviews"] = rev["count"]
    f["reviewer_prior_30d"] = rev["count_30d"]
    f["reviewer_days_since_prev"] = rev["days_since"]
    f["reviewer_prior_rating_mean"] = rev["rating_mean"]
    f["reviewer_prior_rating_std"] = rev["rating_std"]
    f["reviewer_rating_gap"] = f["review_rating"] - rev["rating_mean"]
    f = f.astype("float32")[FEATURE_NAMES]
    if include_year:
        f[YEAR_FEATURE] = date.dt.year.astype("float32")
    return f


def mask_history(X: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    """Hide whole history blocks on random *training* rows so that absent history at
    inference is a familiar, uninformative state rather than a signal."""
    if rate <= 0:
        return X
    X = X.copy()
    rng = np.random.default_rng(seed)
    for block in (PRODUCT_FEATURES, REVIEWER_FEATURES):
        cols = [c for c in block if c in X.columns]
        if cols:
            X.loc[rng.random(len(X)) < rate, cols] = np.nan
    return X
