"""Conservative three-state label construction driven by configs/label_rules.json."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs.settings import PROJECT_ROOT
from utils.helpers import load_json, md_table

RULES_PATH = PROJECT_ROOT / "configs" / "label_rules.json"
SUSPICIOUS, NON_SUSPICIOUS, AMBIGUOUS = 1, 0, -1


def load_rules(path: Path = RULES_PATH) -> dict:
    return load_json(path)


def evidence_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean evidence columns. Unknown (NaN) never counts as affirmative evidence."""
    def col(name):
        return df[name] if name in df else pd.Series(np.nan, index=df.index)

    campaign = col("fake_review_campaign_start_date")
    return pd.DataFrame({
        "product_flagged": col("fake_review_product").eq(1),
        "product_not_flagged": col("fake_review_product").eq(0),
        "reviewer_fake": col("reviewer_classified_fake").eq(1) | col("reviewer_labeled_fake").eq(1),
        "reviewer_honest": col("reviewer_classified_honest").eq(1) | col("reviewer_labeled_honest").eq(1),
        "removed_by_amazon": col("review_is_removed_by_amazon").eq(1),
        "five_star": col("review_rating").eq(5),
        "on_or_after_campaign_start": (pd.to_datetime(col("review_date"), errors="coerce")
                                       >= pd.to_datetime(campaign, errors="coerce")),
    }, index=df.index)


def apply_rule(flags: pd.DataFrame, rule: dict) -> pd.Series:
    def matches(requires, excludes):
        m = flags[requires].all(axis=1)
        return m & ~flags[excludes].any(axis=1) if excludes else m

    pos = matches(rule["positive_requires"], rule["positive_excludes"])
    neg = matches(rule["negative_requires"], rule["negative_excludes"])
    label = pd.Series(AMBIGUOUS, index=flags.index, dtype="int8")
    label[pos & ~neg] = SUSPICIOUS
    label[neg & ~pos] = NON_SUSPICIOUS
    return label


def build_labels(df: pd.DataFrame, rule_name: str | None = None,
                 rules: dict | None = None) -> pd.Series:
    rules = rules or load_rules()
    return apply_rule(evidence_flags(df), rules["rules"][rule_name or rules["primary_rule"]])


def _counts(label: pd.Series) -> dict:
    n_pos, n_neg = int((label == 1).sum()), int((label == 0).sum())
    return {"suspicious": n_pos, "non_suspicious": n_neg, "ambiguous": int((label == -1).sum()),
            "retained": n_pos + n_neg,
            "suspicious_share_of_retained": n_pos / (n_pos + n_neg) if n_pos + n_neg else None}


def audit_labels(df: pd.DataFrame, rules: dict | None = None) -> dict:
    rules = rules or load_rules()
    flags = evidence_flags(df)
    primary = rules["primary_rule"]
    label = apply_rule(flags, rules["rules"][primary])
    f, h = flags["reviewer_fake"], flags["reviewer_honest"]
    pf, pn = flags["product_flagged"], flags["product_not_flagged"]
    amb = label == -1
    # mutually exclusive reasons, first match wins
    reasons, remaining = {}, amb.copy()
    for name, mask in [
        ("contradictory reviewer evidence (fake and honest)", f & h),
        ("product flag missing", ~pf & ~pn),
        ("flagged product, no reviewer evidence", pf & ~f & ~h),
        ("flagged product, reviewer looks honest", pf & h),
        ("unflagged product, no reviewer evidence", pn & ~f & ~h),
        ("unflagged product, reviewer flagged fake", pn & f),
        ("negative candidate disqualified: removed by Amazon", pn & h & flags["removed_by_amazon"]),
    ]:
        reasons[name] = int((remaining & mask).sum())
        remaining &= ~mask
    reasons["other"] = int(remaining.sum())
    return {
        "primary_rule": primary, "total_records": int(len(df)),
        "primary": _counts(label),
        "variants": {n: _counts(apply_rule(flags, r)) for n, r in rules["rules"].items()},
        "evidence_prevalence": {c: int(flags[c].sum()) for c in flags},
        "ambiguous_reasons": reasons,
        "unique": {k: {"products": int(df.loc[label == v, "asin"].nunique()),
                       "reviewers": int(df.loc[label == v, "reviewer_id"].nunique())}
                   for k, v in (("suspicious", 1), ("non_suspicious", 0))},
        "empty_text_among_retained": int((df.get("empty_text", False) & (label >= 0)).sum())
        if "empty_text" in df else 0,
    }


def write_audit_report(audit: dict, path: Path, rules: dict | None = None) -> None:
    rules = rules or load_rules()
    r = rules["rules"][audit["primary_rule"]]
    lines = [
        "# Label audit report", "",
        "Labels are evidence-derived approximations, **not ground truth**. "
        "Unlabelled reviews are never assumed to be honest.", "",
        f"## Primary rule: `{audit['primary_rule']}`", r["description"], "",
        "## Evidence definitions", *[f"- **{k}**: {v}" for k, v in rules["definitions"].items()], "",
        f"- **Positive evidence:** all of {r['positive_requires']}; none of {r['positive_excludes']}",
        f"- **Negative evidence:** all of {r['negative_requires']}; none of {r['negative_excludes']}",
        "- **Ambiguous evidence:** everything else (excluded)", "",
        "## Exclusion rules", *[f"- {e}" for e in rules["exclusions"]], "",
        "## Records", md_table(
            [[n, f"{c['suspicious']:,}", f"{c['non_suspicious']:,}", f"{c['ambiguous']:,}",
              f"{c['retained']:,}",
              "n/a" if c["suspicious_share_of_retained"] is None else f"{c['suspicious_share_of_retained']:.1%}"]
             for n, c in audit["variants"].items()],
            ["Rule", "Suspicious", "Non-suspicious", "Ambiguous (excluded)", "Retained", "Suspicious share"]),
        "", f"Total records: {audit['total_records']:,}. Retained records with empty text (also excluded): "
            f"{audit['empty_text_among_retained']:,}.", "",
        "## Why records are ambiguous (primary rule)",
        md_table([[k, f"{v:,}"] for k, v in audit["ambiguous_reasons"].items()], ["Reason", "Records"]), "",
        "## Evidence prevalence (all records)",
        md_table([[k, f"{v:,}"] for k, v in audit["evidence_prevalence"].items()], ["Evidence", "Records"]), "",
        "## Coverage",
        md_table([[k, f"{v['products']:,}", f"{v['reviewers']:,}"] for k, v in audit["unique"].items()],
                 ["Class", "Products", "Reviewers"]), "",
        "## Structural caveats",
        "- The primary label is a function of a product-level flag and a reviewer-level flag, so every "
        "suspicious record comes from a flagged product and every non-suspicious record from an unflagged one. "
        "A model can therefore score well by recognising product categories, periods or reviewer-activity "
        "patterns. Product-and-reviewer-disjoint evaluation and ablations are used to expose this.",
        "- The reviewer classifications were themselves derived from behavioural/network patterns, so "
        "reviewer-history features are indirect proxies of the target.",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
