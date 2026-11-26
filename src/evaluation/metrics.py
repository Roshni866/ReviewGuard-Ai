"""Metrics, threshold selection, calibration and cluster-bootstrap intervals."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm


def choose_thresholds(y, p, recall_floor=0.95, specificity_floor=0.95) -> dict:
    """Pick thresholds on *validation* data only.

    decision: maximises macro-F1.
    low:  below it is 'Lower Suspicion'  (about recall_floor of suspicious reviews lie above).
    high: at or above is 'Higher Suspicion' (about specificity_floor of non-suspicious lie below).
    """
    y, p = np.asarray(y), np.asarray(p)
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 501)))
    scores = [skm.f1_score(y, p >= t, average="macro", zero_division=0) for t in grid]
    decision = float(grid[int(np.argmax(scores))])
    low = float(np.quantile(p[y == 1], 1 - recall_floor))
    high = float(np.quantile(p[y == 0], specificity_floor))
    low, high = min(low, decision), max(high, decision)
    return {"decision": decision, "low": low, "high": high,
            "criteria": {"decision": "max macro-F1 on validation",
                         "low": f"validation recall >= {recall_floor:.0%} above this score",
                         "high": f"validation specificity >= {specificity_floor:.0%} below this score"}}


def expected_calibration_error(y, p, bins=10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[which == b].mean() - p[which == b].mean()) * np.mean(which == b)
                     for b in range(bins) if np.any(which == b)))


def compute_metrics(y, p, threshold: float, is_probability: bool = True) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    pred = (p >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    out = {
        "n": int(len(y)), "prevalence": float(y.mean()), "threshold": float(threshold),
        "precision": skm.precision_score(y, pred, zero_division=0),
        "recall": skm.recall_score(y, pred, zero_division=0),
        "f1": skm.f1_score(y, pred, zero_division=0),
        "macro_f1": skm.f1_score(y, pred, average="macro", zero_division=0),
        "balanced_accuracy": skm.balanced_accuracy_score(y, pred) if both else None,
        "mcc": skm.matthews_corrcoef(y, pred),
        "accuracy": skm.accuracy_score(y, pred),
        "roc_auc": skm.roc_auc_score(y, p) if both else None,
        "pr_auc": skm.average_precision_score(y, p) if both else None,
        "pr_auc_non_suspicious": skm.average_precision_score(1 - y, -p) if both else None,
        "confusion_matrix": skm.confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "classification_report": skm.classification_report(
            y, pred, labels=[0, 1], target_names=["non_suspicious", "suspicious"],
            output_dict=True, zero_division=0),
    }
    if is_probability:
        out["brier"] = skm.brier_score_loss(y, p)
        out["ece"] = expected_calibration_error(y, p)
    return out


def curves(y, p, points=200) -> dict:
    def thin(*arrays):
        idx = np.unique(np.linspace(0, len(arrays[0]) - 1, min(points, len(arrays[0]))).astype(int))
        return [np.asarray(a)[idx].tolist() for a in arrays]

    fpr, tpr, _ = skm.roc_curve(y, p)
    prec, rec, _ = skm.precision_recall_curve(y, p)
    fpr, tpr = thin(fpr, tpr)
    rec, prec = thin(rec, prec)
    return {"fpr": fpr, "tpr": tpr, "recall": rec, "precision": prec}


def calibration_points(y, p, bins=10) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    used = [b for b in range(bins) if np.any(which == b)]
    return {"mean_predicted": [float(p[which == b].mean()) for b in used],
            "observed": [float(y[which == b].mean()) for b in used],
            "count": [int(np.sum(which == b)) for b in used]}


def threshold_sweep(y, p) -> list[dict]:
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        m = compute_metrics(y, p, t)
        rows.append({k: m[k] for k in ("threshold", "precision", "recall", "f1", "macro_f1",
                                       "balanced_accuracy")} | {"flagged_share": float(np.mean(p >= t))})
    return rows


def cluster_bootstrap(y, p, groups, n=300, seed=42) -> dict:
    """95% intervals for ROC-AUC and PR-AUC, resampling whole products."""
    y, p = np.asarray(y), np.asarray(p)
    _, inverse = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    rng, roc, pr = np.random.default_rng(seed), [], []
    for _ in range(n):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[rows])) == 2:
            roc.append(skm.roc_auc_score(y[rows], p[rows]))
            pr.append(skm.average_precision_score(y[rows], p[rows]))
    ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if v else None
    return {"roc_auc_ci95": ci(roc), "pr_auc_ci95": ci(pr)}
