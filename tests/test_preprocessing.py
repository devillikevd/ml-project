"""Tests for cleaning, phenotype normalization, deduplication, and conflict handling."""

from __future__ import annotations

import pandas as pd

from src.preprocessing.cleaning import (
    clean_genome_metadata,
    standardize_antibiotic_name,
    standardize_species_name,
    standardize_testing_standard,
)
from src.preprocessing.phenotype_processing import process_amr_phenotypes


def test_standardization_helpers():
    assert standardize_antibiotic_name("Trimethoprim-Sulfamethoxazole ") == "trimethoprim/sulfamethoxazole"
    assert standardize_antibiotic_name("Rifampicin") == "rifampin"
    assert standardize_species_name(None, "Escherichia coli strain K12") == "Escherichia coli"
    assert standardize_testing_standard("clsi_non-meningitis") == "CLSI"
    assert standardize_testing_standard("eucast") == "EUCAST"
    assert standardize_testing_standard(None) == "Missing"


def test_phenotype_mapping_preserves_intermediate_and_drops_conflicts():
    # Synthetic fixture for software preprocessing testing only
    df = pd.DataFrame(
        {
            "genome_id": ["g1", "g1", "g2", "g3", "g3", "g4"],
            "antibiotic": ["ciprofloxacin", "ciprofloxacin", "ampicillin", "gentamicin", "gentamicin", "cefepime"],
            "resistant_phenotype": ["Resistant", "Resistant", "Intermediate", "Resistant", "Susceptible", "Nonsusceptible"],
            "evidence": ["Laboratory Method"] * 6,
            "testing_standard": ["CLSI"] * 6,
        }
    )
    clean_df, stats = process_amr_phenotypes(df, conflicting_strategy="drop_ambiguous")

    # g1 duplicate removed -> 1 row (R)
    # g2 Intermediate preserved -> 1 row (I)
    # g3 conflicting R/S dropped -> 0 rows
    # g4 Nonsusceptible unmapped dropped -> 0 rows
    assert stats["exact_duplicates_removed"] == 1
    assert stats["conflicting_pairs_detected"] == 1
    assert stats["conflicting_rows_dropped"] == 2
    assert len(clean_df) == 2
    assert set(clean_df["phenotype_code"]) == {"R", "I"}


def test_clean_genome_metadata_deduplicates_and_bounds():
    df = pd.DataFrame(
        {
            "genome_id": ["g1", "g1", "g2"],
            "genome_length": [5000000, 5000000, -10],
            "gc_content": [50.5, 50.5, 99.9],
            "contigs": [50, 50, 0],
        }
    )
    cleaned = clean_genome_metadata(df)
    assert len(cleaned) == 2
    assert pd.isna(cleaned.loc[1, "genome_length"])
    assert pd.isna(cleaned.loc[1, "gc_content"])
    assert pd.isna(cleaned.loc[1, "contigs"])

