"""Comprehensive classification metrics, calibration, and evaluation plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    labels: Optional[Sequence[Any]] = None,
) -> Dict[str, float]:
    """Compute binary or multi-class classification metrics."""
    unique_classes = np.unique(y_true)
    is_binary = len(unique_classes) == 2

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
    }

    if is_binary:
        metrics["precision_pos"] = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
        metrics["recall_pos"] = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
        metrics["f1_pos"] = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    if y_prob is not None:
        try:
            if is_binary:
                prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                metrics["roc_auc"] = float(roc_auc_score(y_true, prob_pos))
                metrics["pr_auc"] = float(average_precision_score(y_true, prob_pos))
                metrics["brier_score"] = float(brier_score_loss(y_true, prob_pos))
            elif y_prob.ndim == 2:
                metrics["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
        except ValueError:
            pass

    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    title: str,
    out_path: Path | str,
) -> Path:
    """Plot and save a normalized + count confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Phenotype")
    ax.set_ylabel("True Laboratory Phenotype")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_roc_pr_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    out_path: Path | str,
    title_prefix: str = "Primary Binary AMR Classification",
) -> Path:
    """Plot ROC and Precision-Recall curves for multiple models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for name, probs in model_probs.items():
        p_pos = probs[:, 1] if probs.ndim == 2 else probs
        fpr, tpr, _ = roc_curve(y_true, p_pos)
        auc_val = roc_auc_score(y_true, p_pos)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", linewidth=2)

        prec, rec, _ = precision_recall_curve(y_true, p_pos)
        ap_val = average_precision_score(y_true, p_pos)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap_val:.3f})", linewidth=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title(f"{title_prefix} — ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].set_title(f"{title_prefix} — Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_calibration_curve(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    out_path: Path | str,
) -> Path:
    """Plot reliability diagram (calibration curve) for binary models."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for name, probs in model_probs.items():
        p_pos = probs[:, 1] if probs.ndim == 2 else probs
        frac_pos, mean_pred = calibration_curve(y_true, p_pos, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_true, p_pos)
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=f"{name} (Brier={brier:.3f})")

    ax.set_title("Probability Calibration (Reliability Diagram)")
    ax.set_xlabel("Mean Predicted Probability (Resistant)")
    ax.set_ylabel("Observed Fraction of Resistant Isolates")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_model_comparison(results_df: pd.DataFrame, out_path: Path | str) -> Path:
    """Plot bar comparison of F1-Macro, Balanced Accuracy, and ROC-AUC across models."""
    cols = [c for c in ["f1_macro", "balanced_accuracy", "roc_auc", "mcc"] if c in results_df.columns]
    melted = results_df.melt(id_vars=["model"], value_vars=cols, var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=melted, x="Score", y="model", hue="Metric", palette="Set2", ax=ax)
    ax.set_title("Model Performance Comparison on Held-Out Group Test Set")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.set_ylabel("Model")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_threshold_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path | str,
) -> tuple[Path, pd.DataFrame]:
    """Analyze precision, recall, F1-macro, and balanced accuracy across decision thresholds."""
    p_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
    thresholds = np.linspace(0.10, 0.90, 33)
    rows = []
    for thr in thresholds:
        pred = (p_pos >= thr).astype(int)
        rows.append(
            {
                "threshold": float(thr),
                "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
                "precision_R": float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
                "recall_R": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
            }
        )
    thr_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for col in ["f1_macro", "balanced_accuracy", "precision_R", "recall_R"]:
        ax.plot(thr_df["threshold"], thr_df[col], marker=".", linewidth=2, label=col)
    ax.axvline(0.50, color="gray", linestyle="--", label="Default 0.50")
    ax.set_title("Decision Threshold Sensitivity Analysis (Binary R vs S)")
    ax.set_xlabel("Classification Threshold for P(Resistant)")
    ax.set_ylabel("Metric Score")
    ax.legend(loc="best")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out, thr_df


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    n_bootstrap: int = 300,
    random_seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute non-parametric bootstrap 95% confidence intervals on test metrics."""
    rng = np.random.default_rng(random_seed)
    n = len(y_true)
    f1_vals, bal_vals, auc_vals = [], [], []
    p_pos = (y_prob[:, 1] if y_prob.ndim == 2 else y_prob) if y_prob is not None else None

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        if len(np.unique(yt)) < 2:
            continue
        f1_vals.append(float(f1_score(yt, yp, average="macro", zero_division=0)))
        bal_vals.append(float(balanced_accuracy_score(yt, yp)))
        if p_pos is not None:
            auc_vals.append(float(roc_auc_score(yt, p_pos[idx])))

    def _ci(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals)
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    out = {"f1_macro": _ci(f1_vals), "balanced_accuracy": _ci(bal_vals)}
    if auc_vals:
        out["roc_auc"] = _ci(auc_vals)
    return out

