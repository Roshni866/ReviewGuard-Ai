"""The single prediction interface used by the app, scripts and tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs.settings import get_paths
from src.data.cleaning import clean_text
from src.features.behavioural_features import (FEATURE_DESCRIPTIONS, PRODUCT_FEATURES, REVIEWER_FEATURES,
                                               HistoryStore, build_features)
from src.features.text_features import SEP, combine_columns, tokenize
from src.models import bilstm, xgboost_model
from src.models.fusion import FusionModel
from utils.helpers import load_json, sha256_file

LOW, MODERATE, HIGH = "Lower Suspicion", "Moderate Suspicion", "Higher Suspicion"
FLAGGED, NOT_FLAGGED = "Potentially suspicious", "Not flagged as suspicious"
MAX_TEXT_CHARS = 20_000
MAX_BATCH_ROWS = 20_000
INPUT_COLUMNS = ["product_title", "asin", "review_title", "review_text", "review_rating",
                 "number_of_helpful", "number_of_photos", "reviewer_id", "review_date", "review_id"]
ALIASES = {
    "text": "review_text", "review": "review_text", "review_body": "review_text", "body": "review_text",
    "title": "review_title", "headline": "review_title", "rating": "review_rating",
    "stars": "review_rating", "star_rating": "review_rating", "helpful_votes": "number_of_helpful",
    "helpful": "number_of_helpful", "photos": "number_of_photos", "photo_count": "number_of_photos",
    "product_name": "product_title", "product": "product_title", "date": "review_date",
    "user_id": "reviewer_id", "product_id": "asin",
}


class ArtifactError(RuntimeError):
    """Model files are absent, incomplete, altered or unsuitable."""


class InputError(ValueError):
    """The supplied review data cannot be scored."""


def check_artifacts(model_dir: Path, allow_synthetic: bool = False) -> dict:
    manifest_path = Path(model_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"No trained models found: {manifest_path} is missing. Run "
                            "`python -m src.pipeline all`, or fetch models with `python scripts/fetch_models.py`.")
    manifest = load_json(manifest_path)
    missing = [f for f in manifest["required_files"] if not (Path(model_dir) / f).is_file()]
    if missing:
        raise ArtifactError("Model artifacts are incomplete. Missing: " + ", ".join(missing))
    if not manifest.get("ready"):
        raise ArtifactError("The last training run did not complete all hybrid models. "
                            "See reports/metrics/training_status.json.")
    altered = [f for f, digest in manifest["files"].items() if sha256_file(Path(model_dir) / f) != digest]
    if altered:
        raise ArtifactError("Model files differ from the manifest (mixed training runs or corruption): "
                            + ", ".join(altered))
    if manifest["data"].get("synthetic") and not allow_synthetic:
        raise ArtifactError("These models were trained on synthetic test data and are refused. "
                            "Train on the real dataset.")
    return manifest


def normalise_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common column names onto the project schema and verify text is present."""
    df = frame.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={a: b for a, b in ALIASES.items() if a in df.columns and b not in df.columns})
    if df.columns.duplicated().any():
        raise InputError("The file has duplicate column names: "
                         + ", ".join(sorted(set(df.columns[df.columns.duplicated()]))))
    if "review_text" not in df.columns:
        raise InputError("Missing required column 'review_text' (aliases: text, review, body). Found: "
                         + ", ".join(map(str, df.columns)))
    return df.reset_index(drop=True)


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype("string").str.strip() == "")


def validate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return typed inputs and a per-row error message ('' when valid). Absent optional
    values stay missing; supplied-but-invalid values are errors, never silently dropped."""
    out = pd.DataFrame(index=df.index)
    errors = pd.Series("", index=df.index, dtype=object)

    def fail(mask, message):
        mask = mask.fillna(False).astype(bool)
        errors.loc[mask] = errors.loc[mask].map(lambda e: f"{e}; {message}" if e else message)

    def raw(name):
        return df[name] if name in df else pd.Series(np.nan, index=df.index, dtype=object)

    for name in ("review_title", "review_text", "product_title"):
        out[name] = raw(name).map(clean_text)
    fail(out["review_text"] == "", "review text is empty")
    fail(out["review_text"].str.len() > MAX_TEXT_CHARS, f"review text exceeds {MAX_TEXT_CHARS} characters")
    for name, check, message in (
        ("review_rating", lambda v: v.between(1, 5) & (v % 1 == 0), "star rating must be a whole number from 1 to 5"),
        ("number_of_helpful", lambda v: (v >= 0) & (v % 1 == 0), "helpful votes must be a non-negative whole number"),
        ("number_of_photos", lambda v: (v >= 0) & (v % 1 == 0), "photo count must be a non-negative whole number"),
    ):
        supplied = ~_blank(raw(name))
        value = pd.to_numeric(raw(name), errors="coerce").astype("float64")
        bad = supplied & ~(value.notna() & check(value))
        fail(bad, message)
        out[name] = value.mask(bad)
    supplied = ~_blank(raw("review_date"))
    date = pd.to_datetime(raw("review_date").where(supplied), errors="coerce", format="mixed", utc=True)
    date = date.dt.tz_localize(None).dt.normalize()
    fail(supplied & date.isna(), "review date could not be read (use YYYY-MM-DD)")
    fail(date > pd.Timestamp.now() + pd.Timedelta(days=1), "review date is in the future")
    out["review_date"] = date
    for name in ("asin", "reviewer_id", "review_id"):
        out[name] = raw(name).astype("string").str.strip().fillna("")
    return out, errors


class ReviewPredictor:
    def __init__(self, model_dir: str | Path | None = None, allow_synthetic: bool = False):
        self.model_dir = Path(model_dir or get_paths().models)
        self.manifest = check_artifacts(self.model_dir, allow_synthetic)
        try:
            self.text_model, self.vocab, _ = bilstm.load_model(self.model_dir / "bilstm")
            self.booster, _ = xgboost_model.load_model(self.model_dir / "xgboost")
            self.fusion = FusionModel.load(self.model_dir / "fusion" / "fusion.json")
            self.thresholds = load_json(self.model_dir / "fusion" / "thresholds.json")["fusion"]
            self.history = HistoryStore.load(self.model_dir / "xgboost" / "history_store.csv.gz")
            products = pd.read_csv(self.model_dir / "xgboost" / "product_titles.csv.gz",
                                   dtype=str, keep_default_na=False)
        except Exception as exc:
            raise ArtifactError(f"Model artifacts could not be loaded: {type(exc).__name__}: {exc}") from exc
        self.product_by_title = dict(zip(products["title_key"], products["product_key"]))
        self.history_end = self.history.events["review_date"].max()

    def category(self, p: float) -> str:
        if p >= self.thresholds["high"]:
            return HIGH
        return LOW if p < self.thresholds["low"] else MODERATE

    def _score(self, rows: pd.DataFrame, history: HistoryStore):
        rows = rows.copy()
        rows["product_key"] = rows["product_title"].str.casefold().map(self.product_by_title).fillna("")
        features = build_features(rows, history)
        texts = combine_columns(rows["review_title"], rows["review_text"])
        p_text = bilstm.predict_proba(self.text_model, self.vocab.encode(texts))
        p_behaviour = xgboost_model.predict_proba(self.booster, features).astype(float)
        return features, texts, p_text, p_behaviour, self.fusion.predict_proba(p_text, p_behaviour)

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score a table of reviews. Uploaded rows also serve as past-only history context."""
        if len(frame) == 0:
            raise InputError("The file contains no rows.")
        if len(frame) > MAX_BATCH_ROWS:
            raise InputError(f"At most {MAX_BATCH_ROWS:,} rows can be scored at once ({len(frame):,} supplied).")
        rows, errors = validate_rows(normalise_input(frame))
        ok = errors == ""
        out = pd.DataFrame({"row_number": np.arange(1, len(rows) + 1),
                            "review_id": rows["review_id"], "product_title": rows["product_title"],
                            "review_title": rows["review_title"], "review_text": rows["review_text"],
                            "text_probability": np.nan, "behaviour_probability": np.nan,
                            "suspicion_score": np.nan, "category": "", "classification": "",
                            "reviewer_history": "", "product_history": "",
                            "status": np.where(ok, "scored", "not scored"), "error": errors})
        if ok.any():
            valid = rows[ok]
            history = self.history
            if (valid["reviewer_id"] != "").any() or (valid["asin"] != "").any():
                history = history.extended_with(valid)
            features, _, p_t, p_b, p = self._score(valid, history)
            out.loc[ok, "text_probability"] = p_t
            out.loc[ok, "behaviour_probability"] = p_b
            out.loc[ok, "suspicion_score"] = p
            out.loc[ok, "category"] = [self.category(v) for v in p]
            out.loc[ok, "classification"] = np.where(p >= self.thresholds["decision"], FLAGGED, NOT_FLAGGED)
            for kind, col in (("reviewer_history", "reviewer_prior_reviews"),
                              ("product_history", "product_prior_reviews")):
                out.loc[ok, kind] = np.where(features[col].fillna(0) > 0, "available", "unavailable")
        return out

    def _history_status(self, supplied: bool, has_date: bool, count: float) -> dict:
        if not supplied:
            return {"state": "not provided", "detail": "No identifier supplied."}
        if not has_date:
            return {"state": "needs date", "detail": "A review date is required to use past activity only."}
        if np.isnan(count):
            return {"state": "not found", "detail": "No matching activity in the reference data."}
        if count == 0:
            return {"state": "no earlier activity", "detail": "Known, but nothing dated before this review."}
        return {"state": "available", "detail": f"{int(count)} earlier review(s) used."}

    def explain_text(self, combined: str, max_variants: int = 256) -> dict:
        """Occlusion: change in the text model's log-odds when each token is removed."""
        tokens = tokenize(combined)[: min(self.vocab.max_len, max_variants)]
        variants = [tokens] + [tokens[:i] + tokens[i + 1:] for i in range(len(tokens))]
        logits = bilstm.predict_logits(self.text_model, [self.vocab.encode_tokens(v) for v in variants])
        effects = logits[0] - logits[1:]
        items = [{"position": i, "token": t, "effect": 0.0 if t == SEP else float(effects[i]),
                  "known": t in self.vocab.stoi} for i, t in enumerate(tokens)]
        return {"method": "Leave-one-token-out occlusion (change in text-model log-odds)", "tokens": items,
                "truncated": len(tokenize(combined)) > len(tokens), "tokens_used": len(tokens)}

    def predict_one(self, review: dict, explain: bool = True) -> dict:
        frame = pd.DataFrame([{k: review.get(k) for k in INPUT_COLUMNS}])
        rows, errors = validate_rows(frame)
        if errors.iloc[0]:
            raise InputError(errors.iloc[0])
        features, texts, p_t, p_b, p = self._score(rows, self.history)
        row, f = rows.iloc[0], features.iloc[0]
        has_date = pd.notna(row["review_date"])
        product_supplied = bool(row["asin"] or row["product_title"])
        warnings = []
        if has_date and row["review_date"] > self.history_end:
            warnings.append(f"The review is newer than the training data (ends {self.history_end:%d %B %Y}). "
                            "Performance on newer reviews has not been measured.")
        if len(row["review_text"].split()) < 5:
            warnings.append("Very short review: the text signal is weak.")
        ids = self.vocab.encode([texts[0]])[0]
        unknown = float(np.mean(ids == 1))
        if unknown > 0.3:
            warnings.append(f"{unknown:.0%} of words are unknown to the text model (unusual vocabulary or language).")
        result = {
            "text_probability": float(p_t[0]), "behaviour_probability": float(p_b[0]),
            "final_probability": float(p[0]), "category": self.category(float(p[0])),
            "classification": FLAGGED if p[0] >= self.thresholds["decision"] else NOT_FLAGGED,
            "thresholds": {k: self.thresholds[k] for k in ("low", "decision", "high")},
            "history": {
                "reviewer": self._history_status(bool(row["reviewer_id"]), has_date, f["reviewer_prior_reviews"]),
                "product": self._history_status(product_supplied, has_date, f["product_prior_reviews"]),
            },
            "missing_features": [FEATURE_DESCRIPTIONS[c] for c in features.columns if pd.isna(f[c])],
            "warnings": warnings,
            "synthetic_models": bool(self.manifest["data"].get("synthetic")),
        }
        if explain:
            values, base = xgboost_model.contributions(self.booster, features)
            behaviour = [{"feature": c, "description": FEATURE_DESCRIPTIONS[c],
                          "value": None if pd.isna(f[c]) else float(f[c]), "available": bool(pd.notna(f[c])),
                          "history": c in PRODUCT_FEATURES or c in REVIEWER_FEATURES,
                          "shap": float(v)} for c, v in zip(features.columns, values[0])]
            result["explanations"] = {
                "fusion": self.fusion.contributions(float(p_t[0]), float(p_b[0])),
                "behaviour": sorted(behaviour, key=lambda d: -abs(d["shap"])),
                "behaviour_base_log_odds": float(base[0]),
                "text": self.explain_text(texts[0]),
            }
        return result


def safe_for_spreadsheet(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralise cells that spreadsheet programs would execute as formulas."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]):
        out[col] = out[col].map(lambda v: "'" + v if isinstance(v, str) and v and v[0] in "=+-@\t\r" else v)
    return out
