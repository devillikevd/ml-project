"""Feature group definitions, leakage guards, and feature dictionary."""

from __future__ import annotations

from typing import Dict, List, Sequence

TAXONOMIC_CAT_FEATURES: List[str] = [
    "species_clean",
    "genus",
    "family",
    "order",
    "class",
    "phylum",
    "gram_stain",
]

GENOME_STATS_NUM_FEATURES: List[str] = [
    "genome_length",
    "gc_content",
    "contigs",
    "contig_n50",
    "contig_l50",
    "cds",
    "hypothetical_cds_ratio",
    "plfam_cds_ratio",
    "checkm_completeness",
    "checkm_contamination",
    "coarse_consistency",
    "fine_consistency",
    "log10_genome_length",
    "log10_contig_n50",
    "log10_contigs",
    "cds_per_kb",
]

AMR_GENOMIC_NUM_FEATURES: List[str] = [
    "amr_gene_total_hits",
    "amr_unique_genes",
    "amr_card_hits",
    "amr_patric_hits",
    "amr_ndaro_hits",
    "amr_mean_identity",
]

METADATA_CAT_FEATURES: List[str] = [
    "antibiotic_clean",
    "testing_standard_clean",
    "isolation_country",
    "geographic_group",
    "isolation_source",
]

METADATA_NUM_FEATURES: List[str] = [
    "collection_year",
]

FORBIDDEN_LEAKAGE_COLUMNS = {
    "resistant_phenotype",
    "phenotype_code",
    "measurement",
    "measurement_value",
    "measurement_sign",
    "measurement_unit",
    "mic_numeric_eda",
    "evidence",
    "laboratory_typing_method",
    "id",
    "genome_id",
    "genome_name",
    "pmid",
}


def assert_no_leakage_columns(feature_cols: Sequence[str]) -> None:
    """Raise ValueError if any target-leaking or identifier column is in feature_cols."""
    bad = sorted(set(feature_cols) & FORBIDDEN_LEAKAGE_COLUMNS)
    if bad:
        raise ValueError(f"Data leakage detected! Forbidden columns in feature set: {bad}")


def get_feature_dictionary(amr_gene_cols: Sequence[str] = ()) -> List[Dict[str, str]]:
    """Return a structured feature dictionary documenting provenance and role."""
    entries: List[Dict[str, str]] = []
    for c in TAXONOMIC_CAT_FEATURES:
        entries.append({"feature": c, "group": "taxonomic", "dtype": "categorical", "source": "BV-BRC genome"})
    for c in GENOME_STATS_NUM_FEATURES:
        entries.append({"feature": c, "group": "genome_stats", "dtype": "numeric", "source": "BV-BRC genome"})
    for c in AMR_GENOMIC_NUM_FEATURES:
        entries.append({"feature": c, "group": "amr_genomic", "dtype": "numeric", "source": "BV-BRC sp_gene (CARD/PATRIC/NDARO)"})
    for c in amr_gene_cols:
        entries.append({"feature": c, "group": "amr_genomic", "dtype": "binary", "source": "BV-BRC sp_gene presence/absence"})
    for c in METADATA_CAT_FEATURES:
        entries.append({"feature": c, "group": "metadata", "dtype": "categorical", "source": "BV-BRC genome/genome_amr"})
    for c in METADATA_NUM_FEATURES:
        entries.append({"feature": c, "group": "metadata", "dtype": "numeric", "source": "BV-BRC genome"})
    return entries

