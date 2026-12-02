"""Model explainability: Permutation Importance, Native Feature Importance, and Exact TreeSHAP."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

logger = logging.getLogger("amr_pipeline.explainability")


def compute_permutation_importance_df(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 5,
    random_seed: int = 42,
    max_samples: int = 2500,
) -> pd.DataFrame:
    """Compute permutation importance on raw input columns using held-out test data."""
    if len(X_test) > max_samples:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(X_test), size=max_samples, replace=False)
        X_sub = X_test.iloc[idx]
        y_sub = y_test[idx]
    else:
        X_sub = X_test
        y_sub = y_test

    res = permutation_importance(
        pipeline,
        X_sub,
        y_sub,
        scoring="f1_macro",
        n_repeats=n_repeats,
        random_state=random_seed,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "feature": X_sub.columns,
            "importance_mean": res.importances_mean,
            "importance_std": res.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return df.reset_index(drop=True)


def compute_xgboost_treeshap(
    pipeline: Any,
    X_sample: pd.DataFrame,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Compute exact TreeSHAP values using XGBoost's native pred_contribs=True.

    Returns (shap_values_matrix, transformed_feature_names, base_values).
    """
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    X_trans = pre.transform(X_sample)
    feat_names = list(pre.get_feature_names_out())

    booster = clf.get_booster()
    dmat = xgb.DMatrix(X_trans, feature_names=feat_names)
    contribs = booster.predict(dmat, pred_contribs=True)
    # Last column is bias/base value
    shap_vals = contribs[:, :-1]
    base_vals = contribs[:, -1]
    return shap_vals, feat_names, base_vals


def plot_global_shap_summary(
    shap_vals: np.ndarray,
    feature_names: List[str],
    out_path: Path | str,
    top_k: int = 20,
) -> Tuple[Path, pd.DataFrame]:
    """Plot mean(|SHAP|) global feature importance and return summary DataFrame."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    top_df = imp_df.head(top_k).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(top_df["feature"], top_df["mean_abs_shap"], color="#2b5c8f")
    ax.set_title(f"Top {top_k} Global Features by Mean |TreeSHAP Value|")
    ax.set_xlabel("Mean |SHAP Contribution| (log-odds impact)")
    ax.set_ylabel("Transformed Feature")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out, imp_df


def plot_permutation_importance(perm_df: pd.DataFrame, out_path: Path | str, top_k: int = 20) -> Path:
    """Plot top-k permutation importance with error bars."""
    top_df = perm_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_df["feature"], top_df["importance_mean"], xerr=top_df["importance_std"], color="#16a085")
    ax.set_title(f"Top {top_k} Raw Features by Permutation Importance (F1-Macro Drop)")
    ax.set_xlabel("Mean F1-Macro Decrease on Permutation")
    ax.set_ylabel("Input Feature")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_partial_dependence_grid(
    pipeline: Any,
    X_sample: pd.DataFrame,
    features: List[str],
    out_path: Path | str,
) -> Path:
    """Plot 1D Partial Dependence Plots for key numerical genomic features."""
    avail = [f for f in features if f in X_sample.columns and X_sample[f].notna().sum() > 20][:4]
    X_pdp = X_sample.copy()
    for col in avail:
        X_pdp[col] = pd.to_numeric(X_pdp[col], errors="coerce").astype(float)
    fig, axes = plt.subplots(1, len(avail), figsize=(4.5 * len(avail), 4))
    if len(avail) == 1:
        axes = [axes]
    PartialDependenceDisplay.from_estimator(
        pipeline,
        X_pdp,
        features=avail,
        kind="average",
        ax=axes,
        n_jobs=1,
    )
    fig.suptitle("Partial Dependence Plots (Marginal Predicted P(Resistant))", y=1.03)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out

