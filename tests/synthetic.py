"""SYNTHETIC data with the real schema, used only to exercise code. Not research data."""
from __future__ import annotations

import numpy as np
import pandas as pd

SHARED = "the a product it is was this for my with and very works box size color arrived use".split()
HINT = {1: "amazing love great perfect best highly recommend".split(),
        0: "okay broke however returned smaller average decent".split()}


def make_reviews(n: int = 2400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    products = [f"SYN{i:05d}" for i in range(160)]
    flagged = {p: i % 2 == 0 for i, p in enumerate(products)}
    reviewers = [f"SYNR{i:05d}" for i in range(900)]
    kind = {r: ("fake" if i % 3 == 0 else "honest" if i % 3 == 1 else "unknown") for i, r in enumerate(reviewers)}
    rows = []
    for i in range(n):
        reviewer = reviewers[rng.integers(len(reviewers))]
        want_flagged = {"fake": True, "honest": False}.get(kind[reviewer], bool(rng.integers(2)))
        if rng.random() < 0.08:
            want_flagged = not want_flagged
        pool = [p for p in products if flagged[p] == want_flagged]
        product = pool[rng.integers(len(pool))]
        k = 1 if kind[reviewer] == "fake" else 0
        words = list(rng.choice(SHARED, rng.integers(5, 30))) + list(rng.choice(HINT[k if rng.random() > .15 else 1 - k], 3))
        rng.shuffle(words)
        date = pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(rng.integers(0, 1000)))
        rows.append({
            "asin": product, "review_id": f"SYNREV{i:06d}", "reviewer_id": reviewer,
            "review_title": " ".join(words[:3]).title(), "review_text": " ".join(words) + f" {i}",
            "review_rating": int(rng.choice([1, 3, 4, 5], p=[.1, .1, .2, .6])), "review_date": str(date.date()),
            "product_title": f"Synthetic Item {product}", "product_url": None,
            "number_of_helpful": float(rng.poisson(.4)), "number_of_photos": float(rng.poisson(.2)),
            "photo_thumbnail_urls": None, "photo_fullsize_urls": None, "asin_url": None, "review_url": None,
            "reviewer_url": None, "fake_review_campaign_start_date": "2019-01-01" if flagged[product] else None,
            "fake_review_product": flagged[product],
            "reviewer_classified_fake": kind[reviewer] == "fake",
            "reviewer_classified_honest": kind[reviewer] == "honest",
            "reviewer_labeled_fake": np.nan, "reviewer_labeled_honest": np.nan,
            "review_is_removed_by_amazon": float(rng.random() < .05),
        })
    return pd.DataFrame(rows)
