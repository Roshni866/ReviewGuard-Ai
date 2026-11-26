# Exploratory data analysis

381,734 rows, 23 columns, 3,389 products, 334,342 reviewers, 2000-06-12 to 2021-01-19.

Column types, missingness, duplicates: see [data_quality_report.md](data_quality_report.md).

## Ratings
| Stars | Reviews |
|---|---|
| 1 | 110,135 |
| 2 | 44,596 |
| 3 | 53,460 |
| 4 | 106,292 |
| 5 | 67,251 |
![](figures/eda_ratings.png)

## Dates
| Year | Reviews |
|---|---|
| 2000 | 2 |
| 2002 | 2 |
| 2003 | 3 |
| 2004 | 6 |
| 2005 | 9 |
| 2006 | 16 |
| 2007 | 38 |
| 2008 | 71 |
| 2009 | 166 |
| 2010 | 295 |
| 2011 | 681 |
| 2012 | 1,396 |
| 2013 | 3,877 |
| 2014 | 5,438 |
| 2015 | 8,819 |
| 2016 | 13,583 |
| 2017 | 20,120 |
| 2018 | 34,363 |
| 2019 | 88,175 |
| 2020 | 201,781 |
| 2021 | 2,893 |
![](figures/eda_dates.png)

## Reviewer frequency
| Reviews per reviewer | Reviewers |
|---|---|
| 1 | 306,031 |
| 2 | 20,282 |
| 3-5 | 6,833 |
| 6-10 | 956 |
| 11-50 | 229 |
| 51-100 | 8 |
| 100+ | 3 |
![](figures/eda_reviewer_frequency.png)

## Product frequency
| Reviews per product | Products |
|---|---|
| 1 | 52 |
| 2 | 58 |
| 3-5 | 197 |
| 6-10 | 250 |
| 11-50 | 1,206 |
| 51-100 | 586 |
| 100+ | 1,040 |
![](figures/eda_product_frequency.png)

## Text length
| Words | Reviews |
|---|---|
| 0-10 | 67,449 |
| 11-25 | 94,716 |
| 26-50 | 103,839 |
| 51-100 | 79,044 |
| 101-200 | 29,654 |
| 201-400 | 6,101 |
| 400+ | 931 |
![](figures/eda_text_length.png)

## Labels
| State | Reviews |
|---|---|
| Ambiguous | 310,950 |
| Likely suspicious | 56,378 |
| Likely non-suspicious | 14,406 |
![](figures/eda_labels.png)

## Suspicious vs non-suspicious characteristics
| Measure | Likely suspicious | Likely non-suspicious | Ambiguous |
|---|---|---|---|
| reviews | 56,378 | 14,406 | 310,950 |
| mean rating | 4.830 | 4.294 | 2.531 |
| five star share | 0.925 | 0.698 | 0.016 |
| median words | 46.000 | 23.000 | 29.000 |
| with photos share | 0.199 | 0.067 | 0.050 |
| with helpful votes share | 0.152 | 0.157 | 0.242 |
| median reviews per reviewer | 3.000 | 2.000 | 1.000 |
| mean reviews per reviewer | 5.809 | 1.992 | 1.062 |
| year 2020 share | 0.883 | 0.556 | 0.463 |
| removed by amazon share where known | 0.442 | 0.000 | 0.081 |
![](figures/eda_class_comparison.png)

These differences describe the labelled subset. Several (reviewer activity, rating, period) are partly products of how evidence was collected and labels assigned; they are confounders, not proof of deceptive behaviour.

## Correlation (Spearman, numeric variables)
![](figures/eda_correlation.png)
