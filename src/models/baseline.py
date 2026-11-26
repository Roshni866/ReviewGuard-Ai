"""Baselines: TF-IDF + Logistic Regression, TF-IDF + Linear SVM, Random Forest."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.features.text_features import tokenize


def _vectorizer(cfg) -> TfidfVectorizer:
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                           min_df=2, max_features=cfg.tfidf_max_features, sublinear_tf=True, dtype=np.float32)


def scores(model, X) -> np.ndarray:
    """Probability where available, otherwise the SVM decision value (ranking only)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def _select(candidates, X_fit, y_fit, X_tune, y_tune):
    """Choose by mean of ROC-AUC and non-suspicious PR-AUC on the tuning holdout."""
    log, best = [], None
    for params, model in candidates:
        model.fit(X_fit, y_fit)
        s = scores(model, X_tune)
        score = (roc_auc_score(y_tune, s) + average_precision_score(1 - y_tune, -s)) / 2
        log.append({"params": params, "tuning_score": float(score)})
        if best is None or score > best[0]:
            best = (score, params, model)
    return best[1], best[2], log


def train_tfidf(kind: str, texts_fit, y_fit, texts_tune, y_tune, cfg):
    vec = _vectorizer(cfg)
    X_fit, X_tune = vec.fit_transform(texts_fit), vec.transform(texts_tune)
    if kind == "tfidf_logreg":
        cands = [({"C": c}, LogisticRegression(C=c, class_weight="balanced", max_iter=2000)) for c in cfg.logreg_c]
    elif kind == "tfidf_svm":
        cands = [({"C": c}, LinearSVC(C=c, class_weight="balanced", random_state=cfg.seed)) for c in cfg.svm_c]
    else:
        raise ValueError(kind)
    params, model, log = _select(cands, X_fit, y_fit, X_tune, y_tune)
    return Pipeline([("tfidf", vec), ("model", model)]), {"best_params": params, "search": log}


def train_random_forest(X_fit, y_fit, X_tune, y_tune, cfg):
    cands = []
    for depth, leaf in cfg.rf_grid:
        cands.append(({"max_depth": depth, "min_samples_leaf": leaf}, Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("model", RandomForestClassifier(
                n_estimators=cfg.rf_trees, max_depth=depth, min_samples_leaf=leaf,
                class_weight="balanced_subsample", random_state=cfg.seed, n_jobs=cfg.n_jobs))])))
    params, model, log = _select(cands, X_fit, y_fit, X_tune, y_tune)
    return model, {"best_params": params, "search": log}
