"""Static evaluation figures saved under reports/figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from configs.settings import COLORS, MODEL_LABELS

PALETTE = [COLORS["neutral"], "#B08968", "#8AA29E", COLORS["suspicious"], COLORS["secondary"], COLORS["primary"]]
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": COLORS["border"], "text.color": COLORS["text"]})


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def roc_pr(results: dict, prevalence: float, path_dir) -> None:
    for kind, x, y, xl, yl in (("roc", "fpr", "tpr", "False positive rate", "True positive rate"),
                               ("pr", "recall", "precision", "Recall", "Precision")):
        fig, ax = plt.subplots(figsize=(7, 5.2))
        for (name, r), color in zip(results.items(), PALETTE):
            auc = r["test"]["roc_auc" if kind == "roc" else "pr_auc"]
            ax.plot(r["curves"][x], r["curves"][y], label=f"{MODEL_LABELS[name]} ({auc:.3f})", color=color)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "--", color="#BBB", label="Chance")
        else:
            ax.axhline(prevalence, ls="--", color="#BBB", label=f"Prevalence ({prevalence:.3f})")
        ax.set(xlabel=xl, ylabel=yl, title=f"{'ROC' if kind == 'roc' else 'Precision-recall'} curves (held-out test)")
        ax.legend(fontsize=8)
        save(fig, path_dir / f"eval_{kind}_curves.png")


def confusion_matrices(results: dict, path) -> None:
    n = len(results)
    cols = 3
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(11, 3.4 * ((n + cols - 1) // cols)))
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    for ax, (name, r) in zip(np.ravel(axes), results.items()):
        sns.heatmap(r["test"]["confusion_matrix"], annot=True, fmt=",d", cbar=False, cmap="BuGn", ax=ax,
                    xticklabels=["Non-susp.", "Suspicious"], yticklabels=["Non-susp.", "Suspicious"])
        ax.set(title=MODEL_LABELS[name], xlabel="Predicted", ylabel="Label")
    save(fig, path)


def calibration(points: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([0, 1], [0, 1], "--", color="#BBB")
    for (name, pts), color in zip(points.items(), [COLORS["secondary"], COLORS["suspicious"], COLORS["primary"]]):
        ax.plot(pts["mean_predicted"], pts["observed"], "o-", label=MODEL_LABELS[name], color=color)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed suspicious share",
           title="Reliability (held-out test)")
    ax.legend()
    save(fig, path)


def threshold_curves(rows: list[dict], decision: float, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    t = [r["threshold"] for r in rows]
    for key, color in (("precision", COLORS["secondary"]), ("recall", COLORS["suspicious"]),
                       ("macro_f1", COLORS["primary"]), ("balanced_accuracy", COLORS["neutral"])):
        ax.plot(t, [r[key] for r in rows], label=key.replace("_", " "), color=color)
    ax.axvline(decision, ls=":", color=COLORS["text"], label="chosen on validation")
    ax.set(xlabel="Decision threshold", title="Threshold sensitivity of the fused score (validation)")
    ax.legend()
    save(fig, path)


def importance(items: dict, title: str, path) -> None:
    top = sorted(items.items(), key=lambda kv: kv[1], reverse=True)[:18][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh([k for k, _ in top], [v for _, v in top], color=COLORS["primary"])
    ax.set_title(title)
    save(fig, path)


def history_curves(history: list[dict], path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    e = [h["epoch"] for h in history]
    axes[0].plot(e, [h["train_loss"] for h in history], label="train", color=COLORS["secondary"])
    axes[0].plot(e, [h["val_loss"] for h in history], label="early-stopping holdout", color=COLORS["suspicious"])
    axes[0].set(title="BiLSTM loss (class-weighted)", xlabel="Epoch")
    axes[0].legend()
    for key, color in (("val_roc_auc", COLORS["primary"]), ("val_pr_auc", COLORS["neutral"])):
        axes[1].plot(e, [h[key] for h in history], label=key.replace("val_", ""), color=color)
    axes[1].set(title="Holdout ranking metrics", xlabel="Epoch")
    axes[1].legend()
    save(fig, path)
