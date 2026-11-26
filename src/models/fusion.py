"""Logistic-regression fusion of text and behaviour probabilities (stored as plain JSON)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from utils.helpers import load_json, save_json


class FusionModel:
    INPUTS = ("text_probability", "behaviour_probability")

    def __init__(self, coef, intercept: float, reference):
        self.coef = np.asarray(coef, float)
        self.intercept = float(intercept)
        self.reference = np.asarray(reference, float)  # mean OOF inputs, for explanations

    @classmethod
    def fit(cls, p_text, p_behaviour, y, c: float = 1.0) -> "FusionModel":
        """Fit on out-of-fold base predictions only. Unweighted, so the output reflects
        the labelled training prevalence."""
        X = np.column_stack([p_text, p_behaviour])
        if np.isnan(X).any():
            raise ValueError("Fusion inputs contain missing predictions")
        m = LogisticRegression(C=c, max_iter=1000).fit(X, y)
        return cls(m.coef_[0], m.intercept_[0], X.mean(axis=0))

    def predict_proba(self, p_text, p_behaviour) -> np.ndarray:
        z = self.intercept + np.column_stack([p_text, p_behaviour]) @ self.coef
        return 1.0 / (1.0 + np.exp(-z))

    def contributions(self, p_text: float, p_behaviour: float) -> dict:
        """Log-odds shift of each input relative to its average training value."""
        delta = self.coef * (np.array([p_text, p_behaviour]) - self.reference)
        return {"text": float(delta[0]), "behaviour": float(delta[1]),
                "baseline_log_odds": float(self.intercept + self.reference @ self.coef)}

    def to_dict(self) -> dict:
        return {"inputs": list(self.INPUTS), "coef": self.coef.tolist(), "intercept": self.intercept,
                "reference": self.reference.tolist()}

    def save(self, path: Path) -> None:
        save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: Path) -> "FusionModel":
        d = load_json(path)
        return cls(d["coef"], d["intercept"], d["reference"])
