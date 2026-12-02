"""Statistical data audit and feasibility assessment for BV-BRC AMR data."""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.utils.config import resolve_path
from src.utils.helpers import save_json

logger = logging.getLogger("amr_pipeline.statistical_analysis")


def run_data_audit(
    df: pd.DataFrame,
    raw_amr_df: pd.DataFrame | None = None,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Compute comprehensive data quality audit and modeling feasibility statistics."""
    audit: Dict[str, Any] = {}

    if raw_amr_df is not None:
        audit["raw_amr"] = {
            "total_records": int(len(raw_amr_df)),
            "unique_genomes": int(raw_amr_df["genome_id"].nunique(dropna=True)),
            "unique_antibiotics_raw": int(raw_amr_df["antibiotic"].nunique(dropna=True)),
            "evidence_counts": raw_amr_df["evidence"].fillna("Missing").value_counts().to_dict(),
            "raw_phenotype_counts": raw_amr_df["resistant_phenotype"].fillna("Missing").value_counts().to_dict(),
        }

    audit["processed_amr"] = {
        "total_records": int(len(df)),
        "unique_genomes": int(df["genome_id"].nunique()),
        "unique_species": int(df["species_clean"].nunique()),
        "unique_antibiotics": int(df["antibiotic_clean"].nunique()),
        "phenotype_counts": df["phenotype_code"].value_counts().to_dict(),
        "phenotype_proportions": {
            k: round(float(v), 4)
            for k, v in df["phenotype_code"].value_counts(normalize=True).to_dict().items()
        },
        "testing_standard_counts": df["testing_standard_clean"].value_counts().to_dict()
        if "testing_standard_clean" in df.columns
        else {},
        "laboratory_typing_method_counts": df["laboratory_typing_method"].fillna("Missing").value_counts().to_dict()
        if "laboratory_typing_method" in df.columns
        else {},
    }

    # Missingness table
    missing_pct = (df.isna().mean() * 100).round(2).sort_values(ascending=False)
    audit["missingness_percent"] = missing_pct.to_dict()

    # Species-level feasibility
    sp_stats = (
        df.groupby("species_clean")
        .agg(
            records=("phenotype_code", "size"),
            unique_genomes=("genome_id", "nunique"),
            resistant=("phenotype_code", lambda s: int((s == "R").sum())),
            susceptible=("phenotype_code", lambda s: int((s == "S").sum())),
            intermediate=("phenotype_code", lambda s: int((s == "I").sum())),
        )
        .sort_values("records", ascending=False)
    )
    sp_stats["resistant_rate"] = (sp_stats["resistant"] / sp_stats["records"]).round(4)

    # Antibiotic-level feasibility
    ab_stats = (
        df.groupby("antibiotic_clean")
        .agg(
            records=("phenotype_code", "size"),
            unique_genomes=("genome_id", "nunique"),
            resistant=("phenotype_code", lambda s: int((s == "R").sum())),
            susceptible=("phenotype_code", lambda s: int((s == "S").sum())),
            intermediate=("phenotype_code", lambda s: int((s == "I").sum())),
        )
        .sort_values("records", ascending=False)
    )
    ab_stats["resistant_rate"] = (ab_stats["resistant"] / ab_stats["records"]).round(4)

    # Species x Antibiotic feasibility
    combo_stats = (
        df.groupby(["species_clean", "antibiotic_clean"])
        .agg(
            records=("phenotype_code", "size"),
            unique_genomes=("genome_id", "nunique"),
            resistant=("phenotype_code", lambda s: int((s == "R").sum())),
            susceptible=("phenotype_code", lambda s: int((s == "S").sum())),
            intermediate=("phenotype_code", lambda s: int((s == "I").sum())),
        )
        .reset_index()
        .sort_values("records", ascending=False)
    )
    combo_stats["min_binary_class"] = combo_stats[["resistant", "susceptible"]].min(axis=1)

    audit["top_15_species"] = sp_stats.head(15).reset_index().to_dict(orient="records")
    audit["top_20_antibiotics"] = ab_stats.head(20).reset_index().to_dict(orient="records")
    audit["feasible_species_antibiotic_pairs_min30"] = int((combo_stats["min_binary_class"] >= 30).sum())
    audit["top_20_pairs"] = combo_stats.head(20).to_dict(orient="records")

    if cfg is not None:
        reports_dir = resolve_path(cfg["paths"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        save_json(audit, reports_dir / "data_audit_summary.json")
        combo_stats.to_csv(reports_dir / "species_antibiotic_feasibility.csv", index=False)
        sp_stats.reset_index().to_csv(reports_dir / "species_feasibility.csv", index=False)
        ab_stats.reset_index().to_csv(reports_dir / "antibiotic_feasibility.csv", index=False)

    return audit

