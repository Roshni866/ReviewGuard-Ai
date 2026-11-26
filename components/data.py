"""Cached access to reports and models for the pages."""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from configs.settings import get_paths
from src.inference.predictor import ArtifactError, ReviewPredictor, check_artifacts
from utils.helpers import load_json

PATHS = get_paths()


def allow_synthetic() -> bool:
    return os.environ.get("REVIEWGUARD_ALLOW_SYNTHETIC") == "1"


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float):
    return load_json(path)


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float):
    return pd.read_csv(path)


def report(name: str):
    """A metrics JSON/CSV, or None when that experiment has not been run."""
    path = PATHS.metrics / name
    if not path.is_file():
        return None
    reader = _read_csv if path.suffix == ".csv" else _read_json
    return reader(str(path), path.stat().st_mtime)


@st.cache_resource(show_spinner="Loading models")
def _load_predictor(model_dir: str, mtime: float, synthetic: bool) -> ReviewPredictor:
    return ReviewPredictor(model_dir, allow_synthetic=synthetic)


def predictor() -> tuple[ReviewPredictor | None, str | None]:
    manifest = PATHS.models / "manifest.json"
    try:
        mtime = manifest.stat().st_mtime if manifest.is_file() else 0.0
        return _load_predictor(str(PATHS.models), mtime, allow_synthetic()), None
    except ArtifactError as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False, ttl=60)
def model_status() -> dict:
    try:
        m = check_artifacts(PATHS.models, allow_synthetic())
        return {"ready": True, "detail": f"Trained {m['created_utc'][:10]}",
                "synthetic": bool(m["data"].get("synthetic")), "manifest": m}
    except ArtifactError as exc:
        return {"ready": False, "detail": str(exc), "synthetic": False, "manifest": None}


def require_predictor() -> ReviewPredictor:
    model, error = predictor()
    if model is None:
        st.error(f"Predictions are unavailable. {error}")
        st.stop()
    return model
