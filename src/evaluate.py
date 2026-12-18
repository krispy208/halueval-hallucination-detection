"""Evaluation metrics and figures. The positive class (1) is 'hallucinated'."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, y_pred, y_score=None):
    """Accuracy, precision/recall/F1 for the hallucination class, macro-F1, ROC-AUC, PR-AUC, confusion counts."""
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if y_score is not None and len(np.unique(y_score)) > 1:
        m["roc_auc"] = roc_auc_score(y_true, y_score)
        m["pr_auc"] = average_precision_score(y_true, y_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m.update({"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)})
    return m


def plot_confusion(y_true, y_pred, title, path):
    """Save a confusion matrix with counts and row percentages."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum() if cm[i].sum() else 0
            ax.text(j, i, f"{cm[i, j]}\n({pct:.0%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Not halluc.", "Hallucinated"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Not halluc.", "Hallucinated"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_model_comparison(df, subset, path):
    """Save a bar chart of F1, recall, PR-AUC and ROC-AUC for every model and input."""
    metrics = ["f1", "recall", "pr_auc", "roc_auc"]
    d = df[df["subset"] == subset]
    labels = [f"{m}\n({i})" for m, i in zip(d["model"], d["input"].str.replace("query+response", "q+r"))]
    x, w = np.arange(len(d)), 0.2
    fig, ax = plt.subplots(figsize=(max(7, len(d) * 1.1), 3.8))
    for k, met in enumerate(metrics):
        ax.bar(x + (k - 1.5) * w, d[met].fillna(0), w, label=met.upper().replace("_", "-"))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 1.05); ax.set_ylabel("score (test set)")
    ax.set_title(f"HaluEval-{subset}: model comparison"); ax.legend(fontsize=8, ncol=4, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
