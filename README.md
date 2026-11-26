# ReviewGuard AI

**A hybrid deep learning and machine learning framework for online review authenticity detection.**

ReviewGuard AI scores product reviews for *potential* suspiciousness using a BiLSTM on the text, XGBoost on
behavioural information, and a logistic regression that fuses the two probabilities. It explains each score.
**A score is never proof of fraud.**

## Headline results (held-out test)

2,557 reviews from products and reviewers never seen in training; 56.0% labelled suspicious.

| Model | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.732 | 0.730 | 0.731 | 0.695 | 0.759 | 0.772 |
| TF-IDF + Linear SVM | 0.759 | 0.692 | 0.724 | 0.703 | 0.760 | 0.773 |
| Random Forest (behavioural) | 0.853 | 0.914 | 0.882 | 0.860 | 0.933 | 0.943 |
| XGBoost (behavioural) | 0.866 | 0.901 | 0.883 | 0.864 | 0.935 | 0.948 |
| BiLSTM (text) | 0.712 | 0.767 | 0.738 | 0.687 | 0.749 | 0.765 |
| Hybrid fusion | 0.875 | 0.893 | 0.884 | 0.866 | 0.931 | 0.937 |

Read these with the following findings (full tables in `reports/experiment_report.md`):

1. **Fusion does not clearly beat XGBoost alone.** Its macro-F1 is 0.002 higher and its ROC-AUC and PR-AUC are
   slightly lower. The 95% intervals of the two overlap almost completely. Fusion also calibrates worse on test
   (expected calibration error 0.116 vs 0.023).
2. **One feature family carries the behavioural result.** Without product history, XGBoost test ROC-AUC falls
   from 0.935 to 0.796. The earlier mean rating of the product has about 47% of total gain. Every suspicious
   label comes from a flagged product, so this largely recognises *which products* look flagged.
3. **Single reviews without history are much less reliable.** The deployed hybrid then reaches ROC-AUC 0.793
   and wrongly flags 29% of non-suspicious test reviews (16% with full information). With only text and star
   rating it wrongly flags 46%. The app warns about this.
4. **Easier splits look better.** XGBoost reaches ROC-AUC 0.96-0.97 on random, reviewer-grouped and temporal
   splits. Those share products or reviewers with training and should not be quoted as generalisation.

## Objective

Identify potentially suspicious reviews from (1) title and body text, (2) reviewer and product behaviour and
(3) their combination, with a probabilistic score and the factors behind it.

## Dataset

Hollenbeck Amazon public reviews: <https://bretthollenbeck.com/fake-reviews-data/>. Verified on the supplied
archive: 381,734 reviews, 23 columns, 3,389 products, 334,342 reviewers, 12 June 2000 to 19 January 2021
(all matching the previously reported figures; see `reports/data_quality_report.md`). The documentation page
states no data licence and asks users to cite the papers below. Check your right to redistribute anything
derived from the data.

The page uses some different column names (`reviewer_classified_real`, `Deleted_by_amazon`, `Reviewer_label`).
The loader maps the first two. The inspected file uses the project's names.

### Labelling (`configs/label_rules.json`)

| State | Rule | Reviews |
|---|---|---|
| Likely suspicious | product flagged **and** reviewer fake (classified or labelled) **and** no honest signal | 56,378 |
| Likely non-suspicious | product explicitly not flagged **and** reviewer honest **and** no fake signal **and** not removed by Amazon | 14,406 |
| Ambiguous (excluded) | everything else | 310,950 |

Star rating and review date are deliberately not part of the primary rule, so they can be features. The stricter
variant (adds 5-star and on/after campaign start: 36,092 suspicious) is counted in
`reports/label_audit_report.md` but was **not** used to train models. If you switch to it, you must also remove
rating, rating-gap and date features; the pipeline does not do that automatically.

### Dataset limitations

- Product and reviewer classifications do not prove that a given review is fake. Amazon removal is not proof.
- Labels are a function of a product flag and a reviewer flag, so product category, period and reviewer
  activity are confounded with the class. 88% of suspicious reviews are from 2020 (56% of non-suspicious);
  93% are 5-star (70%); their reviewers have far more reviews in the file.
- Reviewer classifications were derived from behavioural patterns, so reviewer history is an indirect proxy.
- Per the documentation, Amazon-removal status is unreliable after 15 June 2020.
- Amazon only, mostly English, ends January 2021. AI-generated reviews are not represented as a studied class.

## Architecture

```
Review input
   |-------------------------------|
 BiLSTM (title <sep> text)     XGBoost (behaviour)
   |                               |
 text probability          behaviour probability
   |---------------|---------------|
     Logistic regression fusion
                   |
        final suspicion score
```

**Text.** Unicode and whitespace normalisation, markup removal; case folding and a regex tokeniser that keeps
punctuation. Vocabulary built from fitting rows only (30,000 max, min frequency 2), 160 tokens. Embedding 96,
BiLSTM 64 per direction, masked mean and max pooling, dropout 0.4, class-weighted loss, early stopping.

**Behaviour.** Defined in `src/features/behavioural_features.py`:

| Group | Features | Why |
|---|---|---|
| Content | rating, log helpful votes, photos, text/word/title length, exclamation and upper-case ratios | Effort and style |
| Date | month, day of week | Timing (year excluded: it mostly encodes data collection) |
| Product history | earlier count, last-30-day count, days since previous, earlier mean rating, rating gap | Bursts and rating shifts |
| Reviewer history | the same, plus rating spread (needs 2+ earlier reviews) | Posting behaviour |

History uses only reviews dated **strictly before** the scored review. No history means missing (XGBoost handles
it natively; the Random Forest pipeline imputes the median and adds indicators; trees need no scaling).
30% of training rows have each history block hidden so absence is familiar at prediction time. IDs are never
model inputs. Helpful votes and photos were observed at collection time; see the ablation without them.

**Fusion.** Trained on out-of-fold probabilities (3 product-grouped folds; reviewers and texts in the held-out
fold are removed from fitting). Thresholds come from the validation split only:

| Threshold | Value | Meaning |
|---|---|---|
| Lower / Moderate | 0.298 | 95% of suspicious validation reviews score above it |
| Flagging | 0.760 | maximises validation macro-F1 |
| Moderate / Higher | 0.951 | 95% of non-suspicious validation reviews score below it |

So a review can be "Moderate Suspicion" and still "Potentially suspicious" (0.760 to 0.951). Scores run high
because 80% of training labels are suspicious. They are not real-world fraud probabilities.

## Folder structure

```
app.py                  Streamlit entry point
pages/ components/      six pages and shared UI
src/data/               loading, validation, cleaning, labelling, EDA
src/features/           text and behavioural pipelines
src/models/             baselines, BiLSTM, XGBoost, fusion
src/evaluation/         splits, metrics, plots, evaluation runner
src/inference/          the single prediction interface (predictor.py)
src/pipeline.py         prepare / train / evaluate
configs/ utils/ styles/ static/ (self-hosted Inter font, with its licence)
data/ models/ reports/  inputs, artifacts, results
notebooks/ demo_data/ tests/ scripts/
```

Added beyond the requested layout: `src/pipeline.py`, `src/data/eda.py`, `src/evaluation/runner.py`,
`scripts/`, `static/`, `.streamlit/config.toml`, `requirements-dev.txt`, `pytest.ini`, `tests/test_app.py`.

## Installation

Python 3.11 or newer (tested on 3.11 and 3.13, Linux).

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                  # app only: requirements.txt
```

## Data setup

Put the archive at `data/raw/public_reviews_dataset_cleaned.csv_.zip` (the CSV also works). An archive saved as
`public_reviews_dataset_cleaned_csv_.zip` is also found. Or pass `--data PATH`, or set `REVIEWGUARD_DATA`.
The archive is never modified or downloaded automatically.

## Preprocessing, training, evaluation

```bash
python -m src.pipeline prepare    # validate, clean, label, EDA -> data/processed, reports
python -m src.pipeline train      # baselines, BiLSTM, XGBoost, fusion -> models/
python -m src.pipeline evaluate   # metrics, ablation, splits, leakage checks, SHAP -> reports/
python -m src.pipeline all        # all three
```

On 2 CPU cores without a GPU: prepare about 1 minute, train about 10, evaluate about 3. GPU is used when
available. Options: `--max-epochs`, `--max-train-rows` (BiLSTM, for slow machines), `--full-splits` (also trains
BiLSTM and fusion on every alternative split; much slower, **not run** for the shipped results),
`--output-root` (write elsewhere). Settings live in `configs/settings.py`. Seed 42. A second full run on the same CPU machine reproduced the main metrics to within 1e-8; GPU runs or other library versions may differ slightly.

Tuning is deliberately small: regularisation for the TF-IDF models, three Random Forest and four XGBoost
settings, early stopping for the BiLSTM (no architecture search), all on a holdout inside the training split.

### Evaluation design

| Split | Use | Main limitation |
|---|---|---|
| Product + reviewer + text disjoint | primary | purging leaves smaller validation/test sets with a different class balance (80% train, 56% test) |
| Product grouped | exploratory | reviewer labels leak |
| Reviewer grouped | exploratory | product labels leak |
| Random stratified | exploratory | optimistic |
| Temporal | exploratory | products and reviewers recur; sharp class drift |

Validation results chose thresholds. Test results were not used to choose models, features or thresholds; the
ablation and missing-input tables are descriptive analyses run on it afterwards. Leakage checks (all passed):
no label-source or ID features, no split overlap, out-of-fold isolation, history unaffected by deleting future
rows, permuted labels near chance, no single feature with AUC of 0.95 or more. They do not remove the
confounding described above.

Explainability: XGBoost gain and TreeSHAP (global and per review), leave-one-token-out occlusion for text, and
fusion log-odds contributions. Highlighted words show model sensitivity, not deception.

## Running the application

```bash
streamlit run app.py
```

Pages: Overview, Review Analyzer, Bulk Analysis, Model Insights, Dataset Explorer, About. Bulk CSVs need only
`review_text` (see `demo_data/sample_reviews.csv`, invented examples); limit 20,000 rows. Earlier rows in an
upload count as history for later ones. "Recently analysed" lasts for the browser session only.

## Tests

```bash
python -m pytest
```

Tests run the whole pipeline on small **synthetic** data in a temporary folder (never reported as results) and
every Streamlit page with and without artifacts. One extra smoke test uses the real models when present.

## Deployment (Streamlit Community Cloud)

1. Push the repository. `.gitignore` excludes the raw archive, processed data and model files. Keep `reports/`
   (aggregates only), which the dashboard pages read.
2. Bundle the models: `python scripts/fetch_models.py --pack model_bundle.zip` and note the SHA-256 it prints.
3. Host the zip privately (private release asset or object storage with a direct HTTPS download URL).
4. In Community Cloud choose `app.py`, pick the Python version under **Advanced settings** (3.11 recommended;
   `runtime.txt` is included as requested but Community Cloud reportedly ignores it), and add secrets:

```toml
REVIEWGUARD_MODEL_URL = "https://..."
REVIEWGUARD_MODEL_SHA256 = "..."
REVIEWGUARD_MODEL_TOKEN = "..."   # optional bearer token
```

The app downloads the bundle at start, refuses a checksum mismatch and never forwards the token on redirects.
Without valid artifacts it shows an error and disables prediction; it never substitutes made-up scores. After a
failed download, reboot the app to retry. A GitHub private-release asset needs the API asset URL and an
`Accept` header, which this script does not send, so prefer storage with a direct or pre-signed URL.

**Privacy:** the bundle includes a history table with hashed reviewer and product IDs, dates and ratings.
Hashing is pseudonymisation, not anonymisation. Keep the bundle private. The app has no authentication; add
access control before exposing it beyond a demonstration.

Cloud deployment itself has not been performed or tested.

## Other limitations

- No evaluation against independently verified fake or genuine reviews.
- Performance on reviews after January 2021, other platforms or other languages is unmeasured.
- The single-review form matches products only by exact title (30% of rows have no title in the source).
- The fused score is not recalibrated to any deployment prevalence.

## Ethics

Use scores to prioritise human review, never to remove content or penalise people automatically. Do not read
writing style, language ability or a new account as dishonesty. Offer a way to contest decisions.

## References

- He, S., Hollenbeck, B., & Proserpio, D. (2022). The Market for Fake Reviews. *Marketing Science*, 41(5), 896-921. https://doi.org/10.1287/mksc.2022.1353
- He, S., Hollenbeck, B., Overgoor, G., Proserpio, D., & Tosyali, A. (2022). Detecting fake-review buyers using network structure: Direct evidence from Amazon. *PNAS*, 119(47). https://doi.org/10.1073/pnas.2211932119
- Feldman, E., Tosyali, A., & Overgoor, G. (2025). Addressing Large-scale Reviewer Recruitment on Amazon: A Reviewer-centric Approach to the Fake Review Problem. https://dx.doi.org/10.2139/ssrn.5156231
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). Bridging Language and Items for Retrieval and Recommendation. https://doi.org/10.48550/arXiv.2403.03952
#   R e v i e w G u a r d - A i  
 