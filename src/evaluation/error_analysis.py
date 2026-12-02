"""Error analysis for resistance prediction models."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def analyze_errors(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute clinically meaningful error breakdowns (FN/FP, species, antibiotic, standard)."""
    df = test_df.copy().reset_index(drop=True)
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df["is_error"] = (df["y_true"] != df["y_pred"]).astype(int)
    df["false_negative_R"] = ((df["y_true"] == 1) & (df["y_pred"] == 0)).astype(int)
    df["false_positive_R"] = ((df["y_true"] == 0) & (df["y_pred"] == 1)).astype(int)

    if y_prob is not None:
        p_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        df["prob_resistant"] = p_pos
        df["low_confidence"] = ((p_pos >= 0.35) & (p_pos <= 0.65)).astype(int)
    else:
        df["low_confidence"] = 0

    summary: Dict[str, Any] = {
        "total_test_samples": int(len(df)),
        "total_errors": int(df["is_error"].sum()),
        "error_rate": round(float(df["is_error"].mean()), 4),
        "false_negatives_resistant_predicted_susceptible": int(df["false_negative_R"].sum()),
        "false_positives_susceptible_predicted_resistant": int(df["false_positive_R"].sum()),
        "low_confidence_predictions": int(df["low_confidence"].sum()),
    }

    if "species_clean" in df.columns:
        sp_err = (
            df.groupby("species_clean")
            .agg(
                samples=("is_error", "size"),
                error_rate=("is_error", "mean"),
                fn_rate=("false_negative_R", "mean"),
                fp_rate=("false_positive_R", "mean"),
            )
            .round(4)
            .sort_values("error_rate", ascending=False)
            .reset_index()
        )
        summary["by_species"] = sp_err.to_dict(orient="records")

    if "antibiotic_clean" in df.columns:
        ab_err = (
            df.groupby("antibiotic_clean")
            .agg(
                samples=("is_error", "size"),
                error_rate=("is_error", "mean"),
                fn_rate=("false_negative_R", "mean"),
                fp_rate=("false_positive_R", "mean"),
            )
            .round(4)
            .sort_values("samples", ascending=False)
            .head(15)
            .reset_index()
        )
        summary["by_top_antibiotics"] = ab_err.to_dict(orient="records")

    if "testing_standard_clean" in df.columns:
        ts_err = (
            df.groupby("testing_standard_clean")
            .agg(
                samples=("is_error", "size"),
                error_rate=("is_error", "mean"),
            )
            .round(4)
            .sort_values("samples", ascending=False)
            .reset_index()
        )
        summary["by_testing_standard"] = ts_err.to_dict(orient="records")

    return summary

