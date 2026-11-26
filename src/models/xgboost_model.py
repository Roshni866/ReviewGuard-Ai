"""XGBoost on behavioural features, with native missing-value handling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from utils.helpers import load_json, save_json


def _params(depth, eta, child, spw, cfg) -> dict:
    return {"objective": "binary:logistic", "eval_metric": "logloss", "max_depth": depth, "eta": eta,
            "min_child_weight": child, "subsample": 0.85, "colsample_bytree": 0.85, "lambda": 1.0,
            "scale_pos_weight": spw, "tree_method": "hist", "seed": cfg.seed, "nthread": cfg.n_jobs}


def train_xgboost(X_fit: pd.DataFrame, y_fit, X_tune: pd.DataFrame, y_tune, cfg, grid=None):
    """Small grid with early stopping on the tuning holdout. Returns (booster, info)."""
    y_fit, y_tune = np.asarray(y_fit), np.asarray(y_tune)
    spw = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    dfit, dtune = xgb.DMatrix(X_fit, label=y_fit), xgb.DMatrix(X_tune, label=y_tune)
    # weight the early-stopping set like the training set so the stopping criterion matches
    dtune.set_weight(np.where(y_tune == 1, spw, 1.0))
    best, log = None, []
    for depth, eta, child in (grid or cfg.xgb_grid):
        booster = xgb.train(_params(depth, eta, child, spw, cfg), dfit, cfg.xgb_rounds,
                            evals=[(dtune, "tune")], early_stopping_rounds=cfg.xgb_early_stop,
                            verbose_eval=False)
        rounds = booster.best_iteration + 1
        booster = booster[:rounds]
        p = booster.predict(dtune)
        score = (roc_auc_score(y_tune, p) + average_precision_score(1 - y_tune, -p)) / 2
        log.append({"max_depth": depth, "eta": eta, "min_child_weight": child, "rounds": rounds,
                    "tuning_score": float(score)})
        if best is None or score > best[0]:
            best = (score, booster, log[-1])
    return best[1], {"scale_pos_weight": spw, "best_params": best[2], "search": log,
                     "features": list(X_fit.columns)}


def predict_proba(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return booster.predict(xgb.DMatrix(X[booster.feature_names]))


def contributions(booster: xgb.Booster, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Exact TreeSHAP values in log-odds: (n, features), and the base values."""
    c = booster.predict(xgb.DMatrix(X[booster.feature_names]), pred_contribs=True)
    return c[:, :-1], c[:, -1]


def gain_importance(booster: xgb.Booster) -> dict:
    gain = booster.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    return {f: gain.get(f, 0.0) / total for f in booster.feature_names}


def save_model(booster: xgb.Booster, info: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    booster.save_model(directory / "model.json")
    save_json(info, directory / "config.json")


def load_model(directory: Path) -> tuple[xgb.Booster, dict]:
    booster = xgb.Booster()
    booster.load_model(directory / "model.json")
    return booster, load_json(directory / "config.json")
