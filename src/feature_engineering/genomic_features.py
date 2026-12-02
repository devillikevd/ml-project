"""Genomic and AMR gene-presence feature engineering."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def add_derived_genomic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add safe, deterministic genome assembly & density derived features."""
    out = df.copy()
    if "genome_length" in out.columns:
        gl = pd.to_numeric(out["genome_length"], errors="coerce")
        out["log10_genome_length"] = np.where(gl > 0, np.log10(gl), np.nan)
    if "contig_n50" in out.columns:
        n50 = pd.to_numeric(out["contig_n50"], errors="coerce")
        out["log10_contig_n50"] = np.where(n50 > 0, np.log10(n50), np.nan)
    if "contigs" in out.columns:
        ctg = pd.to_numeric(out["contigs"], errors="coerce")
        out["log10_contigs"] = np.where(ctg > 0, np.log10(ctg), np.nan)
    if "cds" in out.columns and "genome_length" in out.columns:
        cds = pd.to_numeric(out["cds"], errors="coerce")
        gl = pd.to_numeric(out["genome_length"], errors="coerce")
        out["cds_per_kb"] = np.where((gl > 0) & (cds >= 0), (cds / gl) * 1000.0, np.nan)
    return out


def build_amr_gene_matrix(
    sp_gene_df: pd.DataFrame,
    genome_ids: List[str],
    top_n_genes: int = 50,
    allowed_genes: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Create a binary (0/1) AMR gene presence/absence matrix indexed by genome_id.

    To prevent data leakage, `allowed_genes` can be computed strictly on training
    genomes and passed when transforming test/inference genomes.
    """
    if sp_gene_df.empty:
        return pd.DataFrame({"genome_id": genome_ids})

    sp = sp_gene_df[["genome_id", "gene"]].copy()
    sp["genome_id"] = sp["genome_id"].astype(str).str.strip()
    sp["gene_clean"] = sp["gene"].dropna().astype(str).str.strip()
    genome_set = set(genome_ids)
    sp = sp.loc[sp["genome_id"].isin(genome_set) & sp["gene_clean"].notna() & (sp["gene_clean"] != ""), ["genome_id", "gene_clean"]]

    if allowed_genes is None:
        # Rank genes by number of unique genomes they appear in
        gene_counts = sp.groupby("gene_clean")["genome_id"].nunique().sort_values(ascending=False)
        selected_genes = gene_counts.head(top_n_genes).index.tolist()
    else:
        selected_genes = list(allowed_genes)

    if not selected_genes:
        return pd.DataFrame({"genome_id": genome_ids})

    sp_sub = sp[sp["gene_clean"].isin(selected_genes)].drop_duplicates(subset=["genome_id", "gene_clean"])
    piv = (
        sp_sub.assign(present=1)
        .pivot(index="genome_id", columns="gene_clean", values="present")
        .reindex(index=genome_ids, columns=selected_genes)
        .fillna(0)
        .astype(int)
    )
    piv.columns = [f"amr_gene_{c}" for c in piv.columns]
    return piv.reset_index()

