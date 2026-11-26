"""Schema validation and verification of previously reported dataset statistics."""
from __future__ import annotations

import pandas as pd

from configs.settings import EXPECTED_STATS

REQUIRED_COLUMNS = [
    "asin", "review_id", "reviewer_id", "review_title", "review_text", "review_rating",
    "review_date", "number_of_helpful", "number_of_photos", "fake_review_product",
    "reviewer_classified_fake", "reviewer_classified_honest", "review_is_removed_by_amazon",
]
# Present in the inspected release; older/newer releases may differ.
OPTIONAL_COLUMNS = [
    "product_title", "product_url", "photo_thumbnail_urls", "photo_fullsize_urls", "asin_url",
    "review_url", "reviewer_url", "fake_review_campaign_start_date",
    "reviewer_labeled_fake", "reviewer_labeled_honest",
]


class SchemaError(ValueError):
    pass


def validate_schema(df: pd.DataFrame) -> dict:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise SchemaError("The dataset has no rows.")
    return {
        "missing_optional": [c for c in OPTIONAL_COLUMNS if c not in df.columns],
        "unexpected": [c for c in df.columns if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS],
    }


def verify_statistics(df: pd.DataFrame) -> dict:
    """Compare actual figures against previously reported ones (informative, never fatal)."""
    dates = pd.to_datetime(df["review_date"], errors="coerce", format="mixed")
    actual = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "unique_products": int(df["asin"].nunique()),
        "unique_reviewers": int(df["reviewer_id"].nunique()),
        "date_min": None if dates.isna().all() else str(dates.min().date()),
        "date_max": None if dates.isna().all() else str(dates.max().date()),
    }
    return {k: {"expected": EXPECTED_STATS[k], "actual": v, "match": EXPECTED_STATS[k] == v}
            for k, v in actual.items()}
