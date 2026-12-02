"""Schema and data quality validation for raw and processed AMR datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import pandas as pd

REQUIRED_AMR_COLUMNS: Set[str] = {
    "genome_id",
    "genome_name",
    "antibiotic",
    "resistant_phenotype",
    "evidence",
}

REQUIRED_GENOME_COLUMNS: Set[str] = {
    "genome_id",
    "species",
    "genus",
    "genome_length",
    "gc_content",
}

VALID_PHENOTYPE_CODES: Set[str] = {"R", "S", "I"}


@dataclass
class ValidationReport:
    """Structured result of dataset validation checks."""

    passed: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    summary: Dict[str, object] = field(default_factory=dict)


def validate_raw_amr(df: pd.DataFrame, max_missing_ratio: float = 0.70) -> ValidationReport:
    """Validate raw BV-BRC genome_amr dataframe."""
    errors: List[str] = []
    warnings: List[str] = []

    missing_cols = sorted(REQUIRED_AMR_COLUMNS - set(df.columns))
    if missing_cols:
        errors.append(f"Missing required AMR columns: {missing_cols}")
        return ValidationReport(passed=False, errors=errors)

    if df.empty:
        errors.append("AMR dataframe is empty.")
        return ValidationReport(passed=False, errors=errors)

    non_lab = df["evidence"].dropna().unique().tolist()
    if any(str(v) != "Laboratory Method" for v in non_lab):
        warnings.append(f"Non-laboratory evidence values present: {non_lab}")

    for col in ["genome_id", "antibiotic", "resistant_phenotype"]:
        miss_ratio = float(df[col].isna().mean())
        if miss_ratio > max_missing_ratio:
            errors.append(f"Column '{col}' missing ratio {miss_ratio:.2%} exceeds limit {max_missing_ratio:.2%}.")

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary={
            "rows": int(len(df)),
            "unique_genomes": int(df["genome_id"].nunique(dropna=True)),
            "unique_antibiotics": int(df["antibiotic"].nunique(dropna=True)),
        },
    )


def validate_raw_genome(df: pd.DataFrame) -> ValidationReport:
    """Validate raw BV-BRC genome metadata dataframe."""
    errors: List[str] = []
    warnings: List[str] = []

    missing_cols = sorted(REQUIRED_GENOME_COLUMNS - set(df.columns))
    if missing_cols:
        errors.append(f"Missing required genome columns: {missing_cols}")
        return ValidationReport(passed=False, errors=errors)

    if df["genome_id"].duplicated().any():
        dup_count = int(df["genome_id"].duplicated().sum())
        warnings.append(f"Genome metadata contains {dup_count} duplicate genome_id rows.")

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary={"rows": int(len(df)), "unique_genomes": int(df["genome_id"].nunique(dropna=True))},
    )


def validate_processed_dataset(df: pd.DataFrame) -> ValidationReport:
    """Validate final cleaned & integrated dataset prior to modeling."""
    errors: List[str] = []
    warnings: List[str] = []

    required = {"genome_id", "species_clean", "antibiotic_clean", "phenotype_code"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        errors.append(f"Missing required processed columns: {missing_cols}")
        return ValidationReport(passed=False, errors=errors)

    invalid_phenos = set(df["phenotype_code"].dropna().unique()) - VALID_PHENOTYPE_CODES
    if invalid_phenos:
        errors.append(f"Invalid phenotype_code values found: {sorted(invalid_phenos)}")

    if df.duplicated(subset=["genome_id", "antibiotic_clean"]).any():
        errors.append("Duplicate (genome_id, antibiotic_clean) pairs remain in processed dataset.")

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary={
            "rows": int(len(df)),
            "unique_genomes": int(df["genome_id"].nunique()),
            "unique_species": int(df["species_clean"].nunique()),
            "unique_antibiotics": int(df["antibiotic_clean"].nunique()),
        },
    )

