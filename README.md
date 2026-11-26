# ReviewGuard AI

ReviewGuard AI is an explainable machine-learning application for prioritising online reviews that may deserve human investigation. It combines review text with reviewer and product behaviour signals, then presents the result through a Streamlit dashboard.

> A model score is not proof that a review is fraudulent. ReviewGuard AI is intended for investigation support—not automatic removals, account penalties, or other enforcement decisions.

## Highlights

- Score one review or analyse a CSV batch in a browser.
- Combine a text model, behavioural model, and fusion model.
- Inspect the signals contributing to a prediction.
- Explore data quality, labels, model comparisons, calibration, and robustness checks.
- Run locally or deploy to Streamlit Community Cloud with a private model bundle.

## Results

The primary evaluation uses a held-out split with product, reviewer, and review text separation. It contains 2,557 reviews, of which 56.0% are labelled suspicious.

| Model | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 0.732 | 0.730 | 0.731 | 0.695 | 0.759 | 0.772 |
| TF-IDF + Linear SVM | 0.759 | 0.692 | 0.724 | 0.703 | 0.760 | 0.773 |
| Random Forest | 0.853 | 0.914 | 0.882 | 0.860 | 0.933 | 0.943 |
| XGBoost | 0.866 | 0.901 | 0.883 | 0.864 | 0.935 | 0.948 |
| BiLSTM | 0.712 | 0.767 | 0.738 | 0.687 | 0.749 | 0.765 |
| **Hybrid fusion** | **0.875** | **0.893** | **0.884** | **0.866** | **0.931** | **0.937** |

These figures are dataset-specific and should not be treated as real-world fraud probabilities. Behavioural and product-history features carry much of the predictive signal. See [reports/experiment_report.md](reports/experiment_report.md) for the full analysis.

## Public repository note

> **Public copy.** This copy keeps the trained model artifacts but removes saved review history and product titles. As a result, predictions run without prior product or reviewer activity unless those records are supplied by an upload. The public-copy test result without history is ROC-AUC 0.793, compared with 0.931 when history is available; the false-positive rate among non-suspicious reviews is 29% without history, compared with 16% with it.

To sanitise a private checkout before publishing it, run the following from the repository root:

```powershell
python make_repo_public.py
```

The script keeps only the headers in the two record-level history files, updates their checksums in [models/manifest.json](models/manifest.json), adjusts [.gitignore](.gitignore), and adds the public-copy note to this README. Review the changes before committing them.

## Quick start

### Requirements

- Python 3.11 or newer
- A local checkout of this repository
- The model artifacts in [models/](models/), or a configured model bundle URL

### Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For development and tests:

```powershell
python -m pip install -r requirements-dev.txt
```

### Start the dashboard

```powershell
streamlit run app.py
```

The dashboard contains these pages:

| Page | Purpose |
| --- | --- |
| Overview | Project summary and headline metrics |
| Review Analyzer | Score one review and inspect contributing signals |
| Bulk Analysis | Score reviews uploaded as CSV |
| Model Insights | Compare models and evaluation results |
| Dataset Explorer | Explore dataset statistics and labels |
| About ReviewGuard | Methodology, limitations, and responsible-use guidance |

Use [demo_data/sample_reviews.csv](demo_data/sample_reviews.csv) to try the bulk-analysis page. The file must contain a `review_text` column; the other supported columns are shown in the sample. Uploads are limited to 20,000 rows.

## Model artifacts and deployment

The application validates the files listed in [models/manifest.json](models/manifest.json). The required artifact groups are:

- [models/bilstm/](models/bilstm/) — text model and vocabulary
- [models/xgboost/](models/xgboost/) — behavioural model and lookup tables
- [models/fusion/](models/fusion/) — fusion model and decision thresholds

For hosted deployments, model artifacts can be downloaded at startup from a private HTTPS bundle. Create a bundle after training:

```powershell
python scripts/fetch_models.py --pack model_bundle.zip
```

Configure the following Streamlit secrets or environment variables:

```toml
REVIEWGUARD_MODEL_URL = "https://example.com/model_bundle.zip"
REVIEWGUARD_MODEL_SHA256 = "sha256-of-the-bundle"
REVIEWGUARD_MODEL_TOKEN = "optional-bearer-token"
```

The checksum is required. The token is optional and should be stored as a secret, never committed to the repository. Downloads require HTTPS, do not forward the bearer token across redirects, and are rejected when the checksum does not match.

## Reproduce the pipeline

The training pipeline uses the Hollenbeck Amazon public reviews dataset. Place the dataset archive at:

```text
data/raw/public_reviews_dataset_cleaned.csv_.zip
```

The loader also accepts a CSV file, an alternate archive name, `--data PATH`, or the `REVIEWGUARD_DATA` environment variable.

Run individual stages:

```powershell
python -m src.pipeline prepare
python -m src.pipeline train
python -m src.pipeline evaluate
```

Or run the complete pipeline:

```powershell
python -m src.pipeline all
```

Useful options include `--max-epochs`, `--max-train-rows`, `--full-splits`, and `--output-root`. The default seed is 42. A full CPU run takes approximately one minute for preparation, ten minutes for training, and three minutes for evaluation on the reference machine; hardware and library versions will affect these times.

## How the model works

```text
Review text ───────────────> BiLSTM ───────────┐
                                               ├──> Logistic fusion ──> suspicion score
Review, product, and reviewer behaviour ─> XGBoost ─┘
```

### Text model

The text branch normalises Unicode and whitespace, removes markup, tokenises with regular expressions, and feeds sequences into a bidirectional LSTM. The reference configuration uses a 30,000-token vocabulary, 160-token sequences, 96-dimensional embeddings, and 64 hidden units per direction.

### Behavioural model

The behavioural branch uses review, date, product-history, and reviewer-history features, including ratings, helpful votes, photos, text statistics, activity counts, rating statistics, and time since previous activity. History features are computed using only records dated strictly before the scored review. IDs are lookup keys, not direct model inputs.

### Fusion and thresholds

The fusion model is trained on out-of-fold probabilities from the text and behavioural branches. The current thresholds are:

| Boundary | Score | Meaning |
| --- | ---: | --- |
| Lower / Moderate | 0.298 | 95% of suspicious validation reviews score above this value |
| Flagging | 0.760 | Validation macro-F1 is maximised |
| Moderate / Higher | 0.951 | 95% of non-suspicious validation reviews score below this value |

These are operating thresholds for this labelled sample, not calibrated probabilities of fraud.

## Dataset and labels

The project uses the Hollenbeck Amazon public reviews dataset. The reference archive contains 381,734 reviews, 23 columns, 3,389 products, and 334,342 reviewers from 12 June 2000 through 19 January 2021.

The rules in [configs/label_rules.json](configs/label_rules.json) define three groups:

- **Likely suspicious:** the product is flagged, the reviewer is classified as fake, and there is no honest signal.
- **Likely non-suspicious:** the product is not flagged, the reviewer is classified as honest, there is no fake signal, and Amazon did not remove the review.
- **Ambiguous:** all other records; excluded from training and evaluation.

These labels are evidence-derived rather than independently verified review-level fraud labels. Product-level confounding is substantial, reviewer classifications are behaviour-based, and the dataset is Amazon-focused, mostly English, and current only through January 2021. Generalisation to other platforms, languages, newer reviews, or AI-generated reviews has not been established.

## Repository layout

```text
app.py                  Streamlit entry point
pages/                  Dashboard pages
components/             Shared dashboard components
src/data/               Loading, cleaning, validation, labels, and EDA
src/features/           Text and behavioural feature engineering
src/models/             Baselines, BiLSTM, XGBoost, and fusion
src/inference/          Runtime prediction interface
src/evaluation/         Metrics, plots, splits, and evaluation runner
configs/                Paths, settings, and label rules
scripts/                Model bundle utilities
models/                 Trained model artifacts
reports/                Metrics, figures, and written reports
demo_data/              Small invented CSV for the dashboard
notebooks/              Exploratory notebooks
tests/                  Automated tests
styles/, static/        Dashboard styling and self-hosted fonts
```

## Tests

Run the test suite with:

```powershell
python -m pytest
```

Tests use small synthetic datasets in temporary directories and cover data processing, feature construction, inference, and Streamlit pages. One smoke test uses the real model artifacts when they are available.

## Responsible use

ReviewGuard AI should support a documented human-review process. Do not treat writing style, language ability, account age, or a model score as proof of dishonesty. Before using the application beyond a demonstration, add authentication, access controls, audit logging, privacy safeguards, and a way for affected users to contest decisions.

## References

- He, S., Hollenbeck, B., & Proserpio, D. (2022). *The Market for Fake Reviews*. Marketing Science, 41(5), 896–921. [doi:10.1287/mksc.2022.1353](https://doi.org/10.1287/mksc.2022.1353)
- He, S., Hollenbeck, B., Overgoor, G., Proserpio, D., & Tosyali, A. (2022). *Detecting fake-review buyers using network structure: Direct evidence from Amazon*. PNAS, 119(47). [doi:10.1073/pnas.2211932119](https://doi.org/10.1073/pnas.2211932119)
- Feldman, E., Tosyali, A., & Overgoor, G. (2025). *Addressing Large-scale Reviewer Recruitment on Amazon: A Reviewer-centric Approach to the Fake Review Problem*. [SSRN](https://dx.doi.org/10.2139/ssrn.5156231)
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation*. [arXiv:2403.03952](https://doi.org/10.48550/arXiv.2403.03952)
