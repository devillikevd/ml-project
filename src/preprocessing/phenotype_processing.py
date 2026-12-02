"""Phenotype normalization and conflict resolution for laboratory-confirmed AMR records."""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import pandas as pd

from src.preprocessing.cleaning import (
    parse_numeric_mic,
    standardize_antibiotic_name,
    standardize_testing_standard,
)

logger = logging.getLogger("amr_pipeline.phenotype_processing")

PHENOTYPE_MAP: Dict[str, str] = {
    "resistant": "R",
    "r": "R",
    "susceptible": "S",
    "s": "S",
    "intermediate": "I",
    "i": "I",
}


def process_amr_phenotypes(
    amr_df: pd.DataFrame,
    conflicting_strategy: str = "drop_ambiguous",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Normalize AMR phenotypes, remove exact duplicates, and handle conflicting records.

    Important scientific rules:
    - Retains only records with evidence == 'Laboratory Method' if present.
    - Maps Resistant -> R, Susceptible -> S, Intermediate -> I.
    - Does NOT coerce Intermediate or Nonsusceptible into R or S.
    - Detects conflicting (genome_id, antibiotic_clean) records with different phenotypes.
    """
    df = amr_df.copy()
    stats: Dict[str, int] = {"raw_rows": int(len(df))}

    # Filter strictly to Laboratory Method
    if "evidence" in df.columns:
        df = df[df["evidence"].astype(str).str.strip() == "Laboratory Method"].copy()
    stats["lab_method_rows"] = int(len(df))

    df["genome_id"] = df["genome_id"].astype(str).str.strip()
    df["antibiotic_clean"] = df["antibiotic"].apply(standardize_antibiotic_name)
    df = df.dropna(subset=["genome_id", "antibiotic_clean"]).copy()

    raw_pheno = df["resistant_phenotype"].astype(str).str.strip().str.lower()
    df["phenotype_code"] = raw_pheno.map(PHENOTYPE_MAP)
    unmapped_mask = df["phenotype_code"].isna()
    stats["dropped_unmapped_phenotype_rows"] = int(unmapped_mask.sum())
    df = df[~unmapped_mask].copy()

    df["testing_standard_clean"] = (
        df["testing_standard"].apply(standardize_testing_standard)
        if "testing_standard" in df.columns
        else "Missing"
    )
    if "measurement_value" in df.columns:
        df["mic_numeric_eda"] = df["measurement_value"].apply(parse_numeric_mic)
    else:
        df["mic_numeric_eda"] = float("nan")

    # Remove exact duplicate (genome_id, antibiotic_clean, phenotype_code)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["genome_id", "antibiotic_clean", "phenotype_code"], keep="first").copy()
    stats["exact_duplicates_removed"] = int(before_dedup - len(df))

    # Identify conflicting (genome_id, antibiotic_clean) pairs
    pheno_counts = df.groupby(["genome_id", "antibiotic_clean"])["phenotype_code"].nunique()
    conflicting_keys = pheno_counts[pheno_counts > 1].index
    stats["conflicting_pairs_detected"] = int(len(conflicting_keys))

    if len(conflicting_keys) > 0 and conflicting_strategy == "drop_ambiguous":
        key_series = pd.MultiIndex.from_frame(df[["genome_id", "antibiotic_clean"]])
        is_conflict = key_series.isin(conflicting_keys)
        stats["conflicting_rows_dropped"] = int(is_conflict.sum())
        df = df[~is_conflict].copy()
    else:
        stats["conflicting_rows_dropped"] = 0

    df = df.reset_index(drop=True)
    stats["final_clean_amr_rows"] = int(len(df))
    logger.info("Phenotype processing summary: %s", stats)
    return df, stats

