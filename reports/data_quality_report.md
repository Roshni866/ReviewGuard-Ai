# Data quality report

Source: `public_reviews_dataset_cleaned.csv_.zip` (encoding utf-8, malformed rows skipped: 0).

## Verification of previously reported figures
| Statistic | Reported | Actual | Match |
|---|---|---|---|
| rows | 381734 | 381734 | yes |
| columns | 23 | 23 | yes |
| unique_products | 3389 | 3389 | yes |
| unique_reviewers | 334342 | 334342 | yes |
| date_min | 2000-06-12 | 2000-06-12 | yes |
| date_max | 2021-01-19 | 2021-01-19 | yes |

## Columns
| Column | Type | Missing | Unique |
|---|---|---|---|
| asin | str | 0.00% | 3,389 |
| review_id | str | 0.00% | 381,734 |
| reviewer_id | str | 0.00% | 334,342 |
| review_title | str | 0.24% | 253,390 |
| review_text | str | 0.00% | 372,405 |
| review_rating | int64 | 0.00% | 5 |
| review_date | str | 0.00% | 4,043 |
| product_title | str | 29.90% | 1,691 |
| product_url | str | 29.90% | 1,952 |
| number_of_helpful | float64 | 1.39% | 399 |
| number_of_photos | float64 | 1.39% | 22 |
| photo_thumbnail_urls | str | 94.00% | 22,911 |
| photo_fullsize_urls | str | 94.00% | 22,911 |
| asin_url | str | 0.00% | 3,389 |
| review_url | str | 0.00% | 381,734 |
| reviewer_url | str | 0.00% | 334,342 |
| fake_review_campaign_start_date | str | 62.43% | 206 |
| fake_review_product | bool | 0.00% | 2 |
| reviewer_classified_fake | bool | 0.00% | 2 |
| reviewer_classified_honest | bool | 0.00% | 2 |
| reviewer_labeled_fake | float64 | 78.97% | 2 |
| reviewer_labeled_honest | float64 | 78.97% | 2 |
| review_is_removed_by_amazon | float64 | 22.57% | 2 |

## Duplicates
| Check | Count |
|---|---|
| exact_rows | 0 |
| review_ids | 0 |
| repeated_nonempty_texts | 12,784 |

## Cleaning log
| Item | Count |
|---|---|
| rows_in | 381,734 |
| exact_duplicate_rows | 0 |
| duplicate_review_ids | 0 |
| missing_review_ids | 0 |
| missing_review_title | 926 |
| missing_review_text | 0 |
| missing_product_title | 114,123 |
| invalid_ratings | 0 |
| invalid_review_date | 0 |
| invalid_fake_review_campaign_start_date | 0 |
| missing_number_of_helpful | 5,321 |
| missing_number_of_photos | 5,321 |
| unparsed_fake_review_product | 0 |
| unparsed_reviewer_classified_fake | 0 |
| unparsed_reviewer_classified_honest | 0 |
| unparsed_reviewer_labeled_fake | 0 |
| unparsed_reviewer_labeled_honest | 0 |
| unparsed_review_is_removed_by_amazon | 0 |
| empty_title_and_text | 0 |
| rows_out | 381,734 |

## Low-cardinality field values
- `fake_review_product`: {'False': 221181, 'True': 160553}
- `reviewer_classified_fake`: {'False': 324067, 'True': 57667}
- `reviewer_classified_honest`: {'False': 359120, 'True': 22614}
- `reviewer_labeled_fake`: {'nan': 301453, '0.0': 58143, '1.0': 22138}
- `reviewer_labeled_honest`: {'nan': 301453, '0.0': 69479, '1.0': 10802}
- `review_is_removed_by_amazon`: {'0.0': 256614, 'nan': 86175, '1.0': 38945}

## Notes
- The original archive is never modified; cleaned data is written to `data/processed`.
- Invalid ratings, dates and negative counts become missing; missing values are not zero-filled.
- The dataset documentation (March 2026 update) states Amazon-removal status is not reliably measured after 15 June 2020; such values should be missing rather than 0.
