# Experiment report

Generated from `public_reviews_dataset_cleaned.csv_.zip` (381,734 rows, 70,784 labelled). Metrics treat *likely suspicious* as the positive class. Labels are evidence-derived, not ground truth.

## Training status
| Model | Status | Seconds / error |
|---|---|---|
| TF-IDF + Logistic Regression | trained | 8.4 |
| TF-IDF + Linear SVM | trained | 9.7 |
| Random Forest (behavioural) | trained | 12.9 |
| XGBoost (behavioural) | trained | 3.3 |
| BiLSTM (text) | trained | 242.9 |
| Hybrid fusion | trained | 309.5 |

## Primary split (product-, reviewer- and text-disjoint)
| Part | Rows | Suspicious | Non-suspicious | Suspicious share |
|---|---|---|---|---|
| train | 49,547 | 39,464 | 10,083 | 79.6% |
| val | 3,132 | 1,868 | 1,264 | 59.6% |
| test | 2,557 | 1,431 | 1,126 | 56.0% |

## Validation results (used to choose thresholds; optimistic for threshold metrics)
| Model | Precision | Recall | F1 | Macro-F1 | Bal. acc. | ROC-AUC | PR-AUC | PR-AUC (non-susp.) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.774 | 0.714 | 0.742 | 0.698 | 0.703 | 0.763 | 0.811 | 0.657 |
| TF-IDF + Linear SVM | 0.795 | 0.672 | 0.728 | 0.698 | 0.708 | 0.763 | 0.810 | 0.657 |
| Random Forest (behavioural) | 0.874 | 0.850 | 0.862 | 0.833 | 0.835 | 0.920 | 0.949 | 0.876 |
| XGBoost (behavioural) | 0.891 | 0.834 | 0.862 | 0.836 | 0.842 | 0.922 | 0.951 | 0.880 |
| BiLSTM (text) | 0.748 | 0.747 | 0.748 | 0.687 | 0.687 | 0.745 | 0.795 | 0.645 |
| Hybrid fusion | 0.905 | 0.822 | 0.861 | 0.839 | 0.847 | 0.918 | 0.946 | 0.875 |

## Held-out test results
| Model | Precision | Recall | F1 | Macro-F1 | Bal. acc. | ROC-AUC | PR-AUC | PR-AUC (non-susp.) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.732 | 0.730 | 0.731 | 0.695 | 0.695 | 0.759 | 0.772 | 0.710 |
| TF-IDF + Linear SVM | 0.759 | 0.692 | 0.724 | 0.703 | 0.706 | 0.760 | 0.773 | 0.709 |
| Random Forest (behavioural) | 0.853 | 0.914 | 0.882 | 0.860 | 0.857 | 0.933 | 0.943 | 0.916 |
| XGBoost (behavioural) | 0.866 | 0.901 | 0.883 | 0.864 | 0.862 | 0.935 | 0.948 | 0.920 |
| BiLSTM (text) | 0.712 | 0.767 | 0.738 | 0.687 | 0.686 | 0.749 | 0.765 | 0.706 |
| Hybrid fusion | 0.875 | 0.893 | 0.884 | 0.866 | 0.865 | 0.931 | 0.937 | 0.915 |

95% intervals (bootstrap over test products):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| TF-IDF + Logistic Regression | 0.718 - 0.790 | 0.648 - 0.857 |
| TF-IDF + Linear SVM | 0.718 - 0.791 | 0.649 - 0.858 |
| Random Forest (behavioural) | 0.884 - 0.965 | 0.857 - 0.981 |
| XGBoost (behavioural) | 0.884 - 0.966 | 0.866 - 0.982 |
| BiLSTM (text) | 0.707 - 0.779 | 0.648 - 0.848 |
| Hybrid fusion | 0.880 - 0.963 | 0.839 - 0.981 |

A model that flags everything would have precision and PR-AUC of about 0.560 on test.

![](figures/eval_roc_curves.png)
![](figures/eval_pr_curves.png)
![](figures/eval_confusion_matrices.png)

## Ablation study
| Group | Variant | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test macro-F1 |
|---|---|---|---|---|---|
| XGBoost features | All behavioural features | 0.922 | 0.935 | 0.948 | 0.864 |
| XGBoost features | Without reviewer history | 0.916 | 0.931 | 0.943 | 0.851 |
| XGBoost features | Without product history | 0.809 | 0.796 | 0.815 | 0.722 |
| XGBoost features | Content and date only (no history) | 0.791 | 0.786 | 0.808 | 0.709 |
| XGBoost features | History only | 0.906 | 0.921 | 0.932 | 0.848 |
| XGBoost features | Without star rating | 0.920 | 0.934 | 0.948 | 0.865 |
| XGBoost features | Without helpful votes and photos | 0.919 | 0.934 | 0.947 | 0.852 |
| XGBoost features | Without date features | 0.912 | 0.926 | 0.938 | 0.855 |
| XGBoost features | With review year added | 0.926 | 0.937 | 0.950 | 0.855 |
| Fusion | Text only (BiLSTM) | 0.745 | 0.749 | 0.765 | 0.687 |
| Fusion | Behaviour only (XGBoost) | 0.922 | 0.935 | 0.948 | 0.864 |
| Fusion | Simple average | 0.903 | 0.918 | 0.922 | 0.857 |
| Fusion | Logistic regression fusion | 0.918 | 0.931 | 0.937 | 0.866 |

## Exploratory: alternative splits (test portion of each)

### product_reviewer_disjoint
Primary. No product, reviewer or exact review text is shared between train, validation and test.
*Limitation:* Removing overlapping reviewers discards many validation/test rows (mostly from prolific, suspicious-labelled reviewers), shifting their class balance away from the training balance.

| Part | Rows | Suspicious share | From | To |
|---|---|---|---|---|
| train | 49,547 | 79.6% | 2009-06-19 | 2021-01-19 |
| val | 3,132 | 59.6% | 2014-12-01 | 2021-01-02 |
| test | 2,557 | 56.0% | 2015-05-30 | 2021-01-09 |

| Model | ROC-AUC | PR-AUC | Macro-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.759 | 0.772 | 0.695 |
| TF-IDF + Linear SVM | 0.760 | 0.773 | 0.703 |
| Random Forest (behavioural) | 0.933 | 0.943 | 0.860 |
| XGBoost (behavioural) | 0.935 | 0.948 | 0.864 |
| BiLSTM (text) | 0.749 | 0.765 | 0.687 |
| Hybrid fusion | 0.931 | 0.937 | 0.866 |

### product_grouped
Whole products are held out; reviewers may recur across splits.
*Limitation:* Reviewer-level labels leak: a test reviewer's label may already have been seen in training.

| Part | Rows | Suspicious share | From | To |
|---|---|---|---|---|
| train | 49,547 | 79.6% | 2009-06-19 | 2021-01-19 |
| val | 10,617 | 79.7% | 2013-03-20 | 2021-01-18 |
| test | 10,620 | 79.6% | 2012-03-03 | 2021-01-14 |

| Model | ROC-AUC | PR-AUC | Macro-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.793 | 0.925 | 0.699 |
| XGBoost (behavioural) | 0.946 | 0.985 | 0.854 |

### reviewer_grouped
Whole reviewers are held out; products may recur across splits.
*Limitation:* Product-level labels leak through product-specific vocabulary and product history.

| Part | Rows | Suspicious share | From | To |
|---|---|---|---|---|
| train | 49,546 | 79.7% | 2009-06-19 | 2021-01-19 |
| val | 10,618 | 79.6% | 2013-09-17 | 2021-01-19 |
| test | 10,620 | 79.6% | 2011-06-01 | 2021-01-18 |

| Model | ROC-AUC | PR-AUC | Macro-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.833 | 0.945 | 0.725 |
| XGBoost (behavioural) | 0.970 | 0.992 | 0.878 |

### random_stratified
Rows are shuffled with class stratification.
*Limitation:* Optimistic: the same reviewers, products and near-identical texts appear on both sides.

| Part | Rows | Suspicious share | From | To |
|---|---|---|---|---|
| train | 49,548 | 79.6% | 2009-06-19 | 2021-01-19 |
| val | 10,618 | 79.6% | 2013-01-15 | 2021-01-12 |
| test | 10,618 | 79.6% | 2010-11-13 | 2021-01-11 |

| Model | ROC-AUC | PR-AUC | Macro-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.837 | 0.945 | 0.734 |
| XGBoost (behavioural) | 0.964 | 0.991 | 0.874 |

### temporal
Train on the earliest reviews, validate on later ones, test on the latest.
*Limitation:* Products and reviewers recur; labels cluster in 2019-2020 and class balance drifts sharply. Labels were assigned retrospectively, so this does not simulate live deployment exactly.

| Part | Rows | Suspicious share | From | To |
|---|---|---|---|---|
| train | 49,079 | 76.4% | 2009-06-19 | 2020-05-26 |
| val | 10,936 | 90.8% | 2020-05-27 | 2020-06-24 |
| test | 10,769 | 83.3% | 2020-06-25 | 2021-01-19 |

| Model | ROC-AUC | PR-AUC | Macro-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.828 | 0.954 | 0.705 |
| XGBoost (behavioural) | 0.969 | 0.994 | 0.853 |

## Deployed hybrid model with missing inputs (held-out test)
Same models and threshold; inputs hidden at prediction time.

| Scenario | ROC-AUC | Precision | Recall | Macro-F1 | Non-suspicious wrongly flagged | ECE |
|---|---|---|---|---|---|---|
| All information (as evaluated) | 0.931 | 0.875 | 0.893 | 0.866 | 0.163 | 0.116 |
| No reviewer history | 0.929 | 0.869 | 0.901 | 0.866 | 0.172 | 0.123 |
| No product history | 0.803 | 0.773 | 0.711 | 0.720 | 0.266 | 0.105 |
| No history (typical single review without identifiers) | 0.793 | 0.760 | 0.732 | 0.718 | 0.294 | 0.124 |
| Only text and star rating | 0.760 | 0.696 | 0.835 | 0.687 | 0.463 | 0.218 |

## Leakage checks
| Check | Result |
|---|---|
| No target-source or identifier column is a model feature | passed |
| Primary split shares no review, product, reviewer or text | passed |
| Fusion training predictions come from models that never saw the row, product or reviewer | passed |
| History features unchanged after removing all future reviews | passed |
| XGBoost trained on permuted labels is near chance on test (ROC-AUC 0.40-0.60) | passed |
| No single behavioural feature nearly reproduces the label (AUC < 0.95) | passed |

Passing checks rules out these specific mechanisms only. It does not remove confounding built into the labels (product flag, reviewer activity, collection period).

## Calibration and thresholds
See `metrics/calibration.json`, `metrics/threshold_sensitivity.json`, `metrics/category_bands.json`.

![](figures/eval_calibration.png)
![](figures/eval_thresholds.png)

## Explainability
![](figures/xgb_gain_importance.png)
![](figures/shap_summary.png)

## BiLSTM training
![](figures/bilstm_training.png)
