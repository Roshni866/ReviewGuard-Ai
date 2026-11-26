"""Central configuration: paths, schema, hyper-parameters and design tokens."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_NAME = "public_reviews_dataset_cleaned.csv_.zip"
CSV_NAME = "public_reviews_dataset_cleaned.csv"


@dataclass(frozen=True)
class Paths:
    """All output locations, relative to one root so experiments can be redirected."""

    root: Path

    @property
    def raw(self) -> Path: return self.root / "data" / "raw"
    @property
    def interim(self) -> Path: return self.root / "data" / "interim"
    @property
    def processed(self) -> Path: return self.root / "data" / "processed"
    @property
    def models(self) -> Path: return Path(os.environ.get("REVIEWGUARD_MODEL_DIR") or self.root / "models")
    @property
    def reports(self) -> Path: return self.root / "reports"
    @property
    def figures(self) -> Path: return self.reports / "figures"
    @property
    def metrics(self) -> Path: return self.reports / "metrics"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.interim, self.processed, self.figures, self.metrics):
            p.mkdir(parents=True, exist_ok=True)
        for sub in ("bilstm", "xgboost", "fusion", "baselines"):
            (self.models / sub).mkdir(parents=True, exist_ok=True)
        return self


def get_paths(root: str | os.PathLike | None = None) -> Paths:
    return Paths(Path(root or os.environ.get("REVIEWGUARD_ROOT") or PROJECT_ROOT).resolve())


def find_dataset(explicit: str | os.PathLike | None = None) -> Path:
    """Resolve the dataset from an argument, REVIEWGUARD_DATA, or data/raw."""
    candidates = [explicit, os.environ.get("REVIEWGUARD_DATA")]
    raw = PROJECT_ROOT / "data" / "raw"
    candidates += [raw / ARCHIVE_NAME, raw / "public_reviews_dataset_cleaned_csv_.zip", raw / CSV_NAME]
    if explicit:
        candidates = [explicit]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError(
        f"Dataset not found. Put '{ARCHIVE_NAME}' (or '{CSV_NAME}') in {raw}, "
        "pass --data <path>, or set REVIEWGUARD_DATA."
    )


# Figures reported for a previous inspection; the pipeline re-verifies them.
EXPECTED_STATS = {
    "rows": 381_734, "columns": 23, "unique_products": 3_389,
    "unique_reviewers": 334_342, "date_min": "2000-06-12", "date_max": "2021-01-19",
}


@dataclass
class TrainConfig:
    seed: int = 42
    # splits (fractions are realised through stratified group folds)
    n_split_folds: int = 20
    test_folds: int = 3
    val_folds: int = 3
    oof_folds: int = 3
    inner_folds: int = 8
    # history features: fraction of training rows whose history block is hidden
    history_mask_rate: float = 0.30
    # BiLSTM
    max_vocab: int = 30_000
    min_freq: int = 2
    max_len: int = 160
    embed_dim: int = 96
    hidden_dim: int = 64
    dropout: float = 0.4
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    max_epochs: int = 8
    patience: int = 2
    max_train_rows: int | None = None
    # baselines / boosting
    tfidf_max_features: int = 60_000
    logreg_c: tuple = (0.3, 1.0, 3.0)
    svm_c: tuple = (0.03, 0.1, 0.3)
    rf_grid: tuple = ((10, 5), (18, 5), (None, 20))  # (max_depth, min_samples_leaf)
    rf_trees: int = 200
    xgb_grid: tuple = ((3, 0.05, 5), (5, 0.05, 5), (5, 0.05, 20), (7, 0.03, 10))  # depth, eta, min_child_weight
    xgb_rounds: int = 1500
    xgb_early_stop: int = 60
    # evaluation
    bootstrap: int = 300
    shap_sample: int = 3000
    recall_floor_low: float = 0.95
    specificity_floor_high: float = 0.95
    n_jobs: int = max(1, os.cpu_count() or 1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def quick(cls) -> "TrainConfig":
        """Tiny settings for tests / smoke runs only."""
        return cls(max_vocab=2000, min_freq=1, max_len=40, embed_dim=16, hidden_dim=8,
                   max_epochs=2, patience=1, batch_size=64, tfidf_max_features=2000,
                   logreg_c=(1.0,), svm_c=(0.1,), rf_grid=((6, 5),), rf_trees=20,
                   xgb_grid=((3, 0.1, 1),), xgb_rounds=40, xgb_early_stop=10,
                   bootstrap=20, shap_sample=200, n_split_folds=10, test_folds=2, val_folds=2,
                   inner_folds=5, oof_folds=3)


COLORS = {
    "bg": "#F5F7FA", "sidebar": "#101C2C", "primary": "#239B8E", "secondary": "#7565C8",
    "text": "#172536", "muted": "#748094", "card": "#FFFFFF", "border": "#E5EAF0",
    "suspicious": "#D97757", "low": "#269B8F", "neutral": "#64748B",
}

MODEL_LABELS = {
    "tfidf_logreg": "TF-IDF + Logistic Regression",
    "tfidf_svm": "TF-IDF + Linear SVM",
    "random_forest": "Random Forest (behavioural)",
    "xgboost": "XGBoost (behavioural)",
    "bilstm": "BiLSTM (text)",
    "fusion": "Hybrid fusion",
}
