"""Exploratory data analysis: summary JSON, figures and Markdown reports."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

from configs.settings import COLORS
from src.evaluation.plots import plt, save
from utils.helpers import md_table, save_json

CLASS_NAMES = {1: "Likely suspicious", 0: "Likely non-suspicious", -1: "Ambiguous"}


def _hist(counts: pd.Series, bins, labels) -> dict:
    cut = pd.cut(counts, bins=bins, labels=labels)
    return {str(k): int(v) for k, v in cut.value_counts().reindex(labels).items()}


def _bar(data: dict, title: str, path: Path, color=COLORS["primary"], log=False) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(list(data), list(data.values()), color=color)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=0, labelsize=8)
    save(fig, path)


def run_eda(raw: pd.DataFrame, clean: pd.DataFrame, labels: pd.Series, clean_log: dict,
            verification: dict, reports: Path) -> dict:
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (reports / "metrics").mkdir(parents=True, exist_ok=True)
    df = clean.assign(label=labels.to_numpy())
    df["text_words"] = df["review_text"].str.count(r"\S+")
    freq_bins, freq_labels = [0, 1, 2, 5, 10, 50, 100, np.inf], ["1", "2", "3-5", "6-10", "11-50", "51-100", "100+"]
    reviewer_n = df.groupby("reviewer_id").size()
    product_n = df.groupby("asin").size()
    len_bins = [-1, 10, 25, 50, 100, 200, 400, np.inf]
    len_labels = ["0-10", "11-25", "26-50", "51-100", "101-200", "201-400", "400+"]
    monthly = df.dropna(subset=["review_date"]).groupby(
        [df["review_date"].dt.to_period("M").astype(str), "label"]).size().unstack(fill_value=0)

    class_rows = {}
    for value, name in CLASS_NAMES.items():
        s = df[df["label"] == value]
        if s.empty:
            continue
        per_reviewer = s["reviewer_id"].map(reviewer_n)
        class_rows[name] = {
            "reviews": int(len(s)), "mean_rating": float(s["review_rating"].mean()),
            "five_star_share": float(s["review_rating"].eq(5).mean()),
            "median_words": float(s["text_words"].median()),
            "with_photos_share": float(s["number_of_photos"].gt(0).mean()),
            "with_helpful_votes_share": float(s["number_of_helpful"].gt(0).mean()),
            "median_reviews_per_reviewer": float(per_reviewer.median()),
            "mean_reviews_per_reviewer": float(per_reviewer.mean()),
            "year_2020_share": float(s["review_date"].dt.year.eq(2020).mean()),
            "removed_by_amazon_share_where_known": float(s["review_is_removed_by_amazon"].mean()),
        }
    numeric = df[["review_rating", "number_of_helpful", "number_of_photos", "text_words"]].assign(
        title_chars=df["review_title"].str.len(), reviews_by_reviewer=df["reviewer_id"].map(reviewer_n),
        reviews_of_product=df["asin"].map(product_n))
    corr = numeric.corr(method="spearman")

    summary = {
        "source_file": raw.attrs.get("source"), "encoding": raw.attrs.get("encoding"),
        "malformed_rows_skipped": raw.attrs.get("malformed_rows_skipped"),
        "rows": int(len(raw)), "columns": int(raw.shape[1]),
        "unique_products": int(df["asin"].nunique()), "unique_reviewers": int(df["reviewer_id"].nunique()),
        "date_min": str(df["review_date"].min())[:10], "date_max": str(df["review_date"].max())[:10],
        "verification": verification, "cleaning": clean_log,
        "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "missing_pct": {c: round(float(v) * 100, 3) for c, v in raw.isna().mean().items()},
        "unique_values": {c: int(raw[c].nunique()) for c in raw.columns},
        "flag_distributions": {c: {str(k): int(v) for k, v in raw[c].value_counts(dropna=False).items()}
                               for c in raw.columns if raw[c].nunique() <= 3},
        "duplicates": {"exact_rows": clean_log["exact_duplicate_rows"],
                       "review_ids": clean_log["duplicate_review_ids"],
                       "repeated_nonempty_texts": int(df.loc[df["review_text"] != "", "review_text"]
                                                      .str.lower().duplicated(keep=False).sum())},
        "rating_distribution": {str(int(k)): int(v) for k, v in df["review_rating"].value_counts().sort_index().items()},
        "year_distribution": {str(int(k)): int(v) for k, v in
                              df["review_date"].dt.year.value_counts().sort_index().items()},
        "monthly_by_label": {"month": monthly.index.tolist(),
                             **{CLASS_NAMES[c]: monthly[c].tolist() for c in monthly.columns}},
        "reviewer_frequency": _hist(reviewer_n, freq_bins, freq_labels),
        "product_frequency": _hist(product_n, freq_bins, freq_labels),
        "text_length_words": _hist(df["text_words"], len_bins, len_labels),
        "label_distribution": {CLASS_NAMES[k]: int(v) for k, v in df["label"].value_counts().items()},
        "class_characteristics": class_rows,
        "rating_by_label": {CLASS_NAMES[v]: {str(int(k)): float(x) for k, x in
                            df.loc[df["label"] == v, "review_rating"].value_counts(normalize=True).sort_index().items()}
                            for v in (1, 0) if (df["label"] == v).any()},
        "correlation": {"columns": corr.columns.tolist(), "values": corr.round(4).to_numpy().tolist(),
                        "method": "spearman"},
    }
    save_json(summary, reports / "metrics" / "eda_summary.json")

    miss = {c: v for c, v in summary["missing_pct"].items() if v > 0}
    if miss:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        items = sorted(miss.items(), key=lambda kv: kv[1])
        ax.barh([k for k, _ in items], [v for _, v in items], color=COLORS["neutral"])
        ax.set_title("Missing values (%)")
        save(fig, figures / "eda_missingness.png")
    _bar(summary["rating_distribution"], "Review ratings", figures / "eda_ratings.png")
    _bar(summary["reviewer_frequency"], "Reviewers by number of reviews (log scale)",
         figures / "eda_reviewer_frequency.png", COLORS["secondary"], log=True)
    _bar(summary["product_frequency"], "Products by number of reviews",
         figures / "eda_product_frequency.png", COLORS["secondary"])
    _bar(summary["text_length_words"], "Review length (words)", figures / "eda_text_length.png")
    _bar(summary["label_distribution"], "Evidence-based label states", figures / "eda_labels.png", COLORS["neutral"])

    fig, ax = plt.subplots(figsize=(9, 4))
    dates = pd.PeriodIndex(monthly.index, freq="M").to_timestamp()
    ax.plot(dates, monthly.sum(axis=1), color=COLORS["neutral"], label="All reviews")
    for c, color in ((1, COLORS["suspicious"]), (0, COLORS["low"])):
        if c in monthly:
            ax.plot(dates, monthly[c], color=color, label=CLASS_NAMES[c])
    ax.set_yscale("symlog")
    ax.set_title("Reviews per month (symmetric log scale)")
    ax.legend()
    save(fig, figures / "eda_dates.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for v, color in ((1, COLORS["suspicious"]), (0, COLORS["low"])):
        s = df[df["label"] == v]
        if s.empty:
            continue
        r = s["review_rating"].value_counts(normalize=True).sort_index()
        axes[0].bar(r.index + (0.2 if v == 0 else -0.2), r.values, width=0.4, color=color, label=CLASS_NAMES[v])
        axes[1].hist(np.log1p(s["text_words"]), bins=40, density=True, alpha=0.55, color=color)
        axes[2].hist(np.log1p(s["reviewer_id"].map(reviewer_n)), bins=25, density=True, alpha=0.55, color=color)
    axes[0].set_title("Rating share")
    axes[0].legend(fontsize=7)
    axes[1].set_title("log(1 + words)")
    axes[2].set_title("log(1 + reviews by same reviewer)")
    save(fig, figures / "eda_class_comparison.png")

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="BrBG", center=0, ax=ax)
    ax.set_title("Spearman correlation")
    save(fig, figures / "eda_correlation.png")

    _write_markdown(summary, reports)
    return summary


def _write_markdown(s: dict, reports: Path) -> None:
    quality = [
        "# Data quality report", "",
        f"Source: `{s['source_file']}` (encoding {s['encoding']}, malformed rows skipped: "
        f"{s['malformed_rows_skipped']}).", "", "## Verification of previously reported figures",
        md_table([[k, v["expected"], v["actual"], "yes" if v["match"] else "**no**"]
                  for k, v in s["verification"].items()], ["Statistic", "Reported", "Actual", "Match"]), "",
        "## Columns",
        md_table([[c, s["dtypes"][c], f"{s['missing_pct'][c]:.2f}%", f"{s['unique_values'][c]:,}"]
                  for c in s["dtypes"]], ["Column", "Type", "Missing", "Unique"]), "",
        "## Duplicates", md_table([[k, f"{v:,}"] for k, v in s["duplicates"].items()], ["Check", "Count"]), "",
        "## Cleaning log", md_table([[k, f"{v:,}"] for k, v in s["cleaning"].items()], ["Item", "Count"]), "",
        "## Low-cardinality field values",
        *[f"- `{c}`: {v}" for c, v in s["flag_distributions"].items()], "",
        "## Notes",
        "- The original archive is never modified; cleaned data is written to `data/processed`.",
        "- Invalid ratings, dates and negative counts become missing; missing values are not zero-filled.",
        "- The dataset documentation (March 2026 update) states Amazon-removal status is not reliably "
        "measured after 15 June 2020; such values should be missing rather than 0.",
    ]
    (reports / "data_quality_report.md").write_text("\n".join(quality) + "\n", encoding="utf-8")

    def table(d, head):
        return md_table([[k, f"{v:,}"] for k, v in d.items()], head)

    keys = list(next(iter(s["class_characteristics"].values())))
    eda = [
        "# Exploratory data analysis", "",
        f"{s['rows']:,} rows, {s['columns']} columns, {s['unique_products']:,} products, "
        f"{s['unique_reviewers']:,} reviewers, {s['date_min']} to {s['date_max']}.", "",
        "Column types, missingness, duplicates: see [data_quality_report.md](data_quality_report.md).", "",
        "## Ratings", table(s["rating_distribution"], ["Stars", "Reviews"]), "![](figures/eda_ratings.png)", "",
        "## Dates", table(s["year_distribution"], ["Year", "Reviews"]), "![](figures/eda_dates.png)", "",
        "## Reviewer frequency", table(s["reviewer_frequency"], ["Reviews per reviewer", "Reviewers"]),
        "![](figures/eda_reviewer_frequency.png)", "",
        "## Product frequency", table(s["product_frequency"], ["Reviews per product", "Products"]),
        "![](figures/eda_product_frequency.png)", "",
        "## Text length", table(s["text_length_words"], ["Words", "Reviews"]), "![](figures/eda_text_length.png)", "",
        "## Labels", table(s["label_distribution"], ["State", "Reviews"]), "![](figures/eda_labels.png)", "",
        "## Suspicious vs non-suspicious characteristics",
        md_table([[k.replace("_", " "), *[f"{c[k]:.3f}" if isinstance(c[k], float) else f"{c[k]:,}"
                  for c in s["class_characteristics"].values()]] for k in keys],
                 ["Measure", *s["class_characteristics"]]), "![](figures/eda_class_comparison.png)", "",
        "These differences describe the labelled subset. Several (reviewer activity, rating, period) are "
        "partly products of how evidence was collected and labels assigned; they are confounders, not "
        "proof of deceptive behaviour.", "",
        "## Correlation (Spearman, numeric variables)", "![](figures/eda_correlation.png)",
    ]
    (reports / "eda_report.md").write_text("\n".join(eda) + "\n", encoding="utf-8")
