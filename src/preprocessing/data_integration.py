"""Integrate cleaned AMR phenotypes, genome metadata, and sp_gene AMR annotations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from src.data_collection.data_validator import validate_processed_dataset
from src.preprocessing.cleaning import clean_genome_metadata, standardize_species_name
from src.preprocessing.phenotype_processing import process_amr_phenotypes
from src.utils.config import resolve_path
from src.utils.helpers import save_json, utc_now_iso

logger = logging.getLogger("amr_pipeline.data_integration")


def build_sp_gene_summary(sp_gene_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate genome-level AMR gene counts and source counts from sp_gene."""
    if sp_gene_df.empty:
        return pd.DataFrame(columns=["genome_id", "amr_gene_total_hits", "amr_unique_genes"])

    df = sp_gene_df.copy()
    df["genome_id"] = df["genome_id"].astype(str).str.strip()
    df["gene_clean"] = df["gene"].fillna("unknown").astype(str).str.strip()
    df["source_clean"] = df["source"].fillna("unknown").astype(str).str.strip()

    agg = (
        df.groupby("genome_id")
        .agg(
            amr_gene_total_hits=("gene_clean", "size"),
            amr_unique_genes=("gene_clean", "nunique"),
            amr_card_hits=("source_clean", lambda s: int((s == "CARD").sum())),
            amr_patric_hits=("source_clean", lambda s: int((s == "PATRIC").sum())),
            amr_ndaro_hits=("source_clean", lambda s: int((s == "NDARO").sum())),
            amr_mean_identity=("identity", lambda s: float(pd.to_numeric(s, errors="coerce").mean())),
        )
        .reset_index()
    )
    return agg


def integrate_datasets(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full preprocessing and integration pipeline, saving interim & processed datasets."""
    raw_dir = resolve_path(cfg["paths"]["data_raw"])
    interim_dir = resolve_path(cfg["paths"]["data_interim"])
    processed_dir = resolve_path(cfg["paths"]["data_processed"])
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    amr_raw = pd.read_parquet(raw_dir / "bvbrc_genome_amr_raw.parquet")
    genome_raw = pd.read_parquet(raw_dir / "bvbrc_genome_metadata_raw.parquet")
    sp_gene_raw = pd.read_parquet(raw_dir / "bvbrc_sp_gene_amr_raw.parquet")

    amr_clean, pheno_stats = process_amr_phenotypes(
        amr_raw,
        conflicting_strategy=cfg.get("preprocessing", {}).get("conflicting_record_strategy", "drop_ambiguous"),
    )
    genome_clean = clean_genome_metadata(genome_raw)
    sp_summary = build_sp_gene_summary(sp_gene_raw)

    amr_clean.to_parquet(interim_dir / "amr_clean.parquet", index=False)
    genome_clean.to_parquet(interim_dir / "genome_clean.parquet", index=False)
    sp_summary.to_parquet(interim_dir / "sp_gene_summary.parquet", index=False)

    # Merge AMR + Genome metadata
    genome_cols = [
        c
        for c in [
            "genome_id",
            "species",
            "genus",
            "family",
            "order",
            "class",
            "phylum",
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
            "genome_quality",
            "isolation_country",
            "geographic_group",
            "isolation_source",
            "gram_stain",
            "collection_year",
        ]
        if c in genome_clean.columns
    ]
    merged = amr_clean.merge(genome_clean[genome_cols], on="genome_id", how="left")
    merged = merged.merge(sp_summary, on="genome_id", how="left")

    # Standardize species_clean using genome.species fallback to amr.genome_name
    merged["species_clean"] = [
        standardize_species_name(sp, gn)
        for sp, gn in zip(merged.get("species", pd.Series([None] * len(merged))), merged["genome_name"])
    ]
    merged["species_clean"] = merged["species_clean"].fillna("Unknown")

    # Fill sp_gene summary counts with 0 only for genomes present in sp_summary? No, leave NaN if genome wasn't annotated,
    # or fill 0 if genome was queried and had 0 AMR hits. Since all unique_genome_ids were queried:
    queried_genomes = set(genome_clean["genome_id"].unique())
    in_queried = merged["genome_id"].isin(queried_genomes)
    for col in ["amr_gene_total_hits", "amr_unique_genes", "amr_card_hits", "amr_patric_hits", "amr_ndaro_hits"]:
        if col in merged.columns:
            merged.loc[in_queried & merged[col].isna(), col] = 0

    val_report = validate_processed_dataset(merged)
    if not val_report.passed:
        raise ValueError(f"Processed dataset validation failed: {val_report.errors}")

    out_path = processed_dir / "amr_integrated.parquet"
    merged.to_parquet(out_path, index=False)

    metadata = {
        "created_at_utc": utc_now_iso(),
        "dataset_path": str(out_path),
        "phenotype_processing": pheno_stats,
        "validation_summary": val_report.summary,
        "class_distribution": merged["phenotype_code"].value_counts().to_dict(),
        "top_species": merged["species_clean"].value_counts().head(15).to_dict(),
        "top_antibiotics": merged["antibiotic_clean"].value_counts().head(20).to_dict(),
        "testing_standard_distribution": merged["testing_standard_clean"].value_counts().to_dict(),
    }
    save_json(metadata, processed_dir / "dataset_metadata.json")
    logger.info("Integrated dataset saved: %s (%d rows)", out_path, len(merged))
    return merged, metadata

