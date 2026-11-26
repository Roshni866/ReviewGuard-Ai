# ReviewGuard AI

> **Public copy.** The saved review history and product titles have been removed, so predictions run without past product or reviewer activity unless an upload supplies it. Test results without any history: ROC-AUC 0.793 (0.931 with it), and 29% of non-suspicious reviews wrongly flagged (16% with it). Other results and statements about the history table describe the full private version.

> A hybrid machine-learning application for identifying potentially suspicious online reviews.

ReviewGuard AI combines review text, reviewer behaviour, and product history to produce an explainable suspicion score. It uses a **BiLSTM** for text, **XGBoost** for behavioural features, and a **logistic-regression fusion model** for the final score.

> **Important:** A score is not proof that a review is fraudulent. Use ReviewGuard AI to prioritise human review, never to automatically punish people or remove content.

## What it does

- Analyses individual reviews through a Streamlit dashboard.
- Processes review batches from CSV files.
- Combines text, product-history, and reviewer-history signals.
- Explains behavioural and text contributions to each prediction.
- Provides dataset exploration, model comparisons, robustness checks, and label-audit results.
- Supports local execution and Streamlit Community Cloud deployment.

## Results at a glance

The reported results are from a held-out test set containing 2,557 reviews from products and reviewers not seen during training. The test set contains 56.0% labelled suspicious reviews.

| Model | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 0.732 | 0.730 | 0.731 | 0.695 | 0.759 | 0.772 |
| TF-IDF + Linear SVM | 0.759 | 0.692 | 0.724 | 0.703 | 0.760 | 0.773 |
| Random Forest | 0.853 | 0.914 | 0.882 | 0.860 | 0.933 | 0.943 |
| XGBoost | 0.866 | 0.901 | 0.883 | 0.864 | 0.935 | 0.948 |
| BiLSTM | 0.712 | 0.767 | 0.738 | 0.687 | 0.749 | 0.765 |
| **Hybrid fusion** | **0.875** | **0.893** | **0.884** | **0.866** | **0.931** | **0.937** |

These results should be interpreted carefully. Behavioural features - especially product history - carry much of the predictive signal. The labels are evidence-derived and do not represent independently verified review-level fraud.

See the detailed discussion in [reports/experiment_report.md](reports/experiment_report.md), [reports/data_quality_report.md](reports/data_quality_report.md), and [reports/label_audit_report.md](reports/label_audit_report.md).

## Quick start

### Requirements

- Python 3.11 or newer
- The supplied review dataset for training and dataset exploration
- The trained model artifacts for predictions

### Install

Windows PowerShell:

~~~powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
~~~

For development and testing, install the additional packages:

~~~powershell
pip install -r requirements-dev.txt
~~~

### Run the dashboard

~~~powershell
streamlit run app.py
~~~

The dashboard includes:

| Page | Purpose |
| --- | --- |
| Overview | Project summary and headline metrics |
| Review Analyzer | Score one review and inspect contributing signals |
| Bulk Analysis | Score reviews from a CSV upload |
| Model Insights | Compare models and inspect evaluation results |
| Dataset Explorer | Explore dataset statistics and labels |
| About ReviewGuard | Methodology, limitations, and ethics |

The sample upload format is available at [demo_data/sample_reviews.csv](demo_data/sample_reviews.csv). Bulk uploads require a review_text column and are limited to 20,000 rows.

## Model artifacts

The application needs the files listed in [models/manifest.json](models/manifest.json):

- [models/bilstm/](models/bilstm/) — text model and vocabulary
- [models/xgboost/](models/xgboost/) — behavioural model and history tables
- [models/fusion/](models/fusion/) — fusion model and decision thresholds

The repository intentionally excludes model files and raw data from version control in [.gitignore](.gitignore). For deployment, create a model bundle and host it privately:

~~~powershell
python scripts/fetch_models.py --pack model_bundle.zip
~~~

Configure these Streamlit secrets or environment variables:

~~~toml
REVIEWGUARD_MODEL_URL = "https://..."
REVIEWGUARD_MODEL_SHA256 = "..."
REVIEWGUARD_MODEL_TOKEN = "..." # optional bearer token
~~~

The application verifies the SHA-256 checksum before using downloaded artifacts. If the artifacts are unavailable or invalid, prediction is disabled rather than replaced with fabricated scores.

## Reproduce the pipeline

Place the dataset archive at:

~~~text
data/raw/public_reviews_dataset_cleaned.csv_.zip
~~~

The loader also accepts a CSV file, an alternate archive name, --data PATH, or the REVIEWGUARD_DATA environment variable.

Run the stages independently:

~~~powershell
python -m src.pipeline prepare
python -m src.pipeline train
python -m src.pipeline evaluate
~~~

Or run the complete pipeline:

~~~powershell
python -m src.pipeline all
~~~

Useful options include:

~~~text
--max-epochs       Limit BiLSTM training epochs
--max-train-rows   Limit training rows for slower machines
--full-splits      Run additional, more expensive split experiments
--output-root      Write generated data, models, and reports elsewhere
~~~

The pipeline uses seed 42. A full CPU run takes approximately one minute for preparation, ten minutes for training, and three minutes for evaluation on the reference machine. GPU and library-version differences may change timings and results.

## Architecture

~~~text
Review input
    ├── title + body text ──> BiLSTM ────────┐
    └── reviewer/product data -> XGBoost ────┼──> Logistic fusion
                                             └──> Final suspicion score
~~~

### Text model

- Unicode and whitespace normalisation
- Markup removal and regex tokenisation
- Vocabulary capped at 30,000 tokens
- Sequence length capped at 160 tokens
- 96-dimensional embeddings
- Bidirectional LSTM with 64 hidden units per direction
- Masked mean/max pooling and dropout

### Behavioural model

Features cover:

- Review content: rating, helpful votes, photos, text length, word count, title length, punctuation, and uppercase ratios
- Date: month and day of week
- Product history: previous review count, recent activity, time since the previous review, mean rating, and rating gap
- Reviewer history: equivalent history features plus rating spread

History features use only reviews dated strictly before the scored review. IDs are used for history lookup but are not direct model inputs.

### Fusion model

The fusion model is trained on out-of-fold probabilities from the text and behavioural models. Thresholds are selected using the validation split:

| Boundary | Score | Meaning |
| --- | ---: | --- |
| Lower / Moderate | 0.298 | 95% of suspicious validation reviews score above this value |
| Flagging | 0.760 | Validation macro-F1 is maximised |
| Moderate / Higher | 0.951 | 95% of non-suspicious validation reviews score below this value |

These scores are not calibrated real-world fraud probabilities. They reflect the labelled sample and its class balance.

## Dataset and labelling

The project uses the Hollenbeck Amazon public reviews dataset. The supplied archive contains 381,734 reviews, 23 columns, 3,389 products, and 334,342 reviewers, covering 12 June 2000 to 19 January 2021.

The default labelling rules are defined in [configs/label_rules.json](configs/label_rules.json):

| Label | Rule |
| --- | --- |
| Likely suspicious | Product flagged, reviewer classified as fake, and no honest signal |
| Likely non-suspicious | Product not flagged, reviewer classified as honest, no fake signal, and not removed by Amazon |
| Ambiguous | Everything else; excluded from training and evaluation |

The labels have important limitations:

- Product and reviewer classifications do not prove that an individual review is fake.
- Suspicious labels come from flagged products, so product-level confounding is substantial.
- Reviewer classifications were derived from behavioural patterns.
- Amazon removal status is unreliable after 15 June 2020 according to the dataset documentation.
- The data is Amazon-focused, mostly English, and ends in January 2021.
- Performance on newer reviews, other platforms, other languages, or AI-generated reviews is unmeasured.

## Project structure

~~~text
app.py                  Streamlit entry point
pages/                  Dashboard pages
components/             Shared dashboard components
src/data/               Loading, cleaning, validation, labelling, and EDA
src/features/           Text and behavioural feature engineering
src/models/             Baselines, BiLSTM, XGBoost, and fusion
src/inference/          Runtime prediction interface
src/evaluation/         Metrics, plots, splits, and evaluation runner
configs/                Paths, settings, and labelling rules
scripts/                Model bundle utilities
models/                 Trained model artifacts
reports/                Evaluation metrics, figures, and reports
demo_data/              Small invented CSV for the dashboard
notebooks/              Exploratory notebook
tests/                  Automated tests
styles/, static/        Dashboard styling and self-hosted fonts
~~~

## Tests

Run the test suite with:

~~~powershell
python -m pytest
~~~

Tests use small synthetic data in temporary directories. They cover data processing, feature construction, inference, and Streamlit pages. One smoke test uses the real model artifacts when they are available.

## Evaluation design

The primary split keeps products, reviewers, and review text disjoint between training and evaluation. Additional random, product-grouped, reviewer-grouped, and temporal splits are exploratory only and can be optimistic because they allow different forms of overlap or distribution shift.

The evaluation pipeline also checks for:

- Label-source and ID leakage
- Split overlap
- Out-of-fold isolation
- Future-history contamination
- Permuted-label performance
- Dominant single-feature leakage

## Ethics and responsible use

ReviewGuard AI should support human investigation, not automate enforcement. Do not treat writing style, language ability, account age, or a model score as proof of dishonesty. Provide affected users with a way to contest decisions, and add authentication and access controls before exposing the application beyond a demonstration.

## References

- He, S., Hollenbeck, B., & Proserpio, D. (2022). *The Market for Fake Reviews*. Marketing Science, 41(5), 896-921. [doi:10.1287/mksc.2022.1353](https://doi.org/10.1287/mksc.2022.1353)
- He, S., Hollenbeck, B., Overgoor, G., Proserpio, D., & Tosyali, A. (2022). *Detecting fake-review buyers using network structure: Direct evidence from Amazon*. PNAS, 119(47). [doi:10.1073/pnas.2211932119](https://doi.org/10.1073/pnas.2211932119)
- Feldman, E., Tosyali, A., & Overgoor, G. (2025). *Addressing Large-scale Reviewer Recruitment on Amazon: A Reviewer-centric Approach to the Fake Review Problem*. [SSRN](https://dx.doi.org/10.2139/ssrn.5156231)
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation*. [arXiv:2403.03952](https://doi.org/10.48550/arXiv.2403.03952)

#   R e v i e w G u a r d - A i  
 