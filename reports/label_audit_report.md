# Label audit report

Labels are evidence-derived approximations, **not ground truth**. Unlabelled reviews are never assumed to be honest.

## Primary rule: `evidence_default`
Two independent affirmative signals (product level and reviewer level) that agree, with no contradicting reviewer signal.

## Evidence definitions
- **reviewer_fake**: reviewer_classified_fake is true OR reviewer_labeled_fake == 1
- **reviewer_honest**: reviewer_classified_honest is true OR reviewer_labeled_honest == 1
- **product_flagged**: fake_review_product is true
- **product_not_flagged**: fake_review_product is explicitly false (missing is NOT false)

- **Positive evidence:** all of ['product_flagged', 'reviewer_fake']; none of ['reviewer_honest']
- **Negative evidence:** all of ['product_not_flagged', 'reviewer_honest']; none of ['reviewer_fake', 'removed_by_amazon']
- **Ambiguous evidence:** everything else (excluded)

## Exclusion rules
- Any record satisfying neither the positive nor the negative rule is ambiguous and excluded from supervised training and evaluation.
- Records with contradictory reviewer evidence (both fake and honest) are ambiguous.
- Records with both an empty title and empty text are excluded from supervised experiments.
- Amazon removal alone never makes a review positive; it only disqualifies a negative.

## Records
| Rule | Suspicious | Non-suspicious | Ambiguous (excluded) | Retained | Suspicious share |
|---|---|---|---|---|---|
| evidence_default | 56,378 | 14,406 | 310,950 | 70,784 | 79.6% |
| strict_campaign_5star | 36,092 | 14,406 | 331,236 | 50,498 | 71.5% |

Total records: 381,734. Retained records with empty text (also excluded): 0.

## Why records are ambiguous (primary rule)
| Reason | Records |
|---|---|
| contradictory reviewer evidence (fake and honest) | 169 |
| product flag missing | 0 |
| flagged product, no reviewer evidence | 96,515 |
| flagged product, reviewer looks honest | 7,528 |
| unflagged product, no reviewer evidence | 204,938 |
| unflagged product, reviewer flagged fake | 1,215 |
| negative candidate disqualified: removed by Amazon | 585 |
| other | 0 |

## Evidence prevalence (all records)
| Evidence | Records |
|---|---|
| product_flagged | 160,553 |
| product_not_flagged | 221,181 |
| reviewer_fake | 57,762 |
| reviewer_honest | 22,688 |
| removed_by_amazon | 38,945 |
| five_star | 67,251 |
| on_or_after_campaign_start | 93,015 |

## Coverage
| Class | Products | Reviewers |
|---|---|---|
| suspicious | 1,416 | 22,756 |
| non_suspicious | 1,548 | 10,198 |

## Structural caveats
- The primary label is a function of a product-level flag and a reviewer-level flag, so every suspicious record comes from a flagged product and every non-suspicious record from an unflagged one. A model can therefore score well by recognising product categories, periods or reviewer-activity patterns. Product-and-reviewer-disjoint evaluation and ablations are used to expose this.
- The reviewer classifications were themselves derived from behavioural/network patterns, so reviewer-history features are indirect proxies of the target.
