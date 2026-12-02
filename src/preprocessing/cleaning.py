"""Data cleaning and standardization utilities for BV-BRC AMR and genome data."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

ANTIBIOTIC_ALIASES = {
    "trimethoprim-sulfamethoxazole": "trimethoprim/sulfamethoxazole",
    "trimethoprim / sulfamethoxazole": "trimethoprim/sulfamethoxazole",
    "co-trimoxazole": "trimethoprim/sulfamethoxazole",
    "amoxicillin-clavulanic acid": "amoxicillin/clavulanic acid",
    "amoxicillin-clavulanate": "amoxicillin/clavulanic acid",
    "ampicillin-sulbactam": "ampicillin/sulbactam",
    "piperacillin-tazobactam": "piperacillin/tazobactam",
    "ticarcillin-clavulanic acid": "ticarcillin/clavulanic acid",
    "ceftazidime-avibactam": "ceftazidime/avibactam",
    "rifampicin": "rifampin",
    "cefuroxime sodium": "cefuroxime",
    "cefuroxime axetil": "cefuroxime",
}

NUMERIC_GENOME_COLS = [
    "genome_length",
    "gc_content",
    "contigs",
    "contig_n50",
    "contig_l50",
    "cds",
    "patric_cds",
    "refseq_cds",
    "hypothetical_cds",
    "hypothetical_cds_ratio",
    "plfam_cds_ratio",
    "checkm_completeness",
    "checkm_contamination",
    "coarse_consistency",
    "fine_consistency",
]


def standardize_antibiotic_name(value: object) -> Optional[str]:
    """Normalize antibiotic names to lowercase canonical forms."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = re.sub(r"\s+", " ", str(value).strip().lower())
    if not s or s in {"nan", "none", "unknown", ""}:
        return None
    return ANTIBIOTIC_ALIASES.get(s, s)


def standardize_species_name(species_val: object, genome_name_val: object = None) -> Optional[str]:
    """Extract and normalize binomial bacterial species name."""
    raw = None
    if species_val is not None and not (isinstance(species_val, float) and np.isnan(species_val)):
        s = str(species_val).strip()
        if s and s.lower() not in {"nan", "none", "unknown"}:
            raw = s
    if raw is None and genome_name_val is not None and not (isinstance(genome_name_val, float) and np.isnan(genome_name_val)):
        g = str(genome_name_val).strip()
        if g and g.lower() not in {"nan", "none", "unknown"}:
            raw = g
    if raw is None:
        return None

    # Remove bracketed prefixes like [Clostridium] -> Clostridium
    raw = re.sub(r"[\[\]]", "", raw)
    tokens = raw.split()
    if len(tokens) >= 2:
        genus = tokens[0].capitalize()
        sp = tokens[1].lower()
        if sp in {"sp.", "sp", "subsp.", "cf."}:
            return f"{genus} sp."
        return f"{genus} {sp}"
    return tokens[0].capitalize() if tokens else None


def standardize_testing_standard(value: object) -> str:
    """Normalize testing standard family (CLSI, EUCAST, NARMS, WHO, Other, Missing)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Missing"
    s = str(value).strip().lower()
    if not s or s in {"nan", "none"}:
        return "Missing"
    if "clsi" in s and "eucast" in s:
        return "CLSI/EUCAST"
    if "clsi" in s:
        return "CLSI"
    if "eucast" in s:
        return "EUCAST"
    if "narms" in s:
        return "NARMS"
    if "who" in s:
        return "WHO"
    if "bsac" in s:
        return "BSAC"
    return "Other"


def parse_numeric_mic(value: object) -> float:
    """Parse numeric MIC value for EDA only (never used as a predictor when target is MIC-derived)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return np.nan
    try:
        return float(m.group(0))
    except ValueError:
        return np.nan


def clean_genome_metadata(genome_df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate and clean BV-BRC genome metadata dataframe."""
    df = genome_df.copy()
    df["genome_id"] = df["genome_id"].astype(str).str.strip()
    df = df.dropna(subset=["genome_id"])
    df = df.drop_duplicates(subset=["genome_id"], keep="first").reset_index(drop=True)

    for col in NUMERIC_GENOME_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "gc_content" in df.columns:
        df.loc[(df["gc_content"] < 10) | (df["gc_content"] > 90), "gc_content"] = np.nan
    if "genome_length" in df.columns:
        df.loc[df["genome_length"] <= 0, "genome_length"] = np.nan
    if "contigs" in df.columns:
        df.loc[df["contigs"] <= 0, "contigs"] = np.nan

    if "completion_date" in df.columns:
        dt = pd.to_datetime(df["completion_date"], errors="coerce", utc=True)
        df["collection_year"] = dt.dt.year
        df.loc[(df["collection_year"] < 1980) | (df["collection_year"] > 2026), "collection_year"] = np.nan
    else:
        df["collection_year"] = np.nan

    for cat_col in ["genus", "family", "order", "class", "phylum", "isolation_country", "geographic_group", "isolation_source", "gram_stain", "genome_quality"]:
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].fillna("Missing").astype(str).str.strip()
            df.loc[df[cat_col].isin(["", "nan", "None", "none"]), cat_col] = "Missing"

    return df

