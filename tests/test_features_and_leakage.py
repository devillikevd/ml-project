"""Tests for feature generation, leakage prevention, and group-aware splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.validation import stratified_group_train_test_split
from src.feature_engineering.feature_pipeline import build_preprocessor, select_features_by_groups
from src.feature_engineering.genomic_features import add_derived_genomic_features, build_amr_gene_matrix
from src.feature_engineering.metadata_features import assert_no_leakage_columns


def test_leakage_guard_raises_on_forbidden_columns():
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_no_leakage_columns(["genome_length", "measurement_value"])
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_no_leakage_columns(["gc_content", "resistant_phenotype"])


def test_derived_features_and_gene_matrix():
    df = pd.DataFrame({"genome_id": ["g1", "g2"], "genome_length": [5000000, 4000000], "contig_n50": [100000, 50000], "contigs": [20, 40], "cds": [4500, 3800]})
    out = add_derived_genomic_features(df)
    assert "log10_genome_length" in out.columns
    assert "cds_per_kb" in out.columns

    sp = pd.DataFrame({"genome_id": ["g1", "g1", "g2"], "gene": ["blaCTX-M", "gyrA", "gyrA"]})
    mat = build_amr_gene_matrix(sp, ["g1", "g2"], top_n_genes=5)
    assert mat.loc[mat["genome_id"] == "g1", "amr_gene_blaCTX-M"].iloc[0] == 1
    assert mat.loc[mat["genome_id"] == "g2", "amr_gene_blaCTX-M"].iloc[0] == 0


def test_stratified_group_split_zero_overlap():
    # Synthetic fixture for group-splitting verification only
    rng = np.random.default_rng(42)
    rows = []
    for g in range(30):
        target = g % 2
        for ab in ["ampicillin", "ciprofloxacin", "gentamicin"]:
            rows.append({"genome_id": f"g_{g}", "antibiotic_clean": ab, "target": target})
    df = pd.DataFrame(rows)
    tr_idx, te_idx = stratified_group_train_test_split(df, target_col="target", group_col="genome_id", n_splits=5)
    tr_groups = set(df.iloc[tr_idx]["genome_id"])
    te_groups = set(df.iloc[te_idx]["genome_id"])
    assert len(tr_groups & te_groups) == 0


def test_preprocessor_handles_missing_and_unseen_categories():
    df = pd.DataFrame(
        {
            "species_clean": ["Escherichia coli"] * 12 + ["Klebsiella pneumoniae"] * 12,
            "antibiotic_clean": ["ciprofloxacin"] * 24,
            "genome_length": [5e6] * 23 + [np.nan],
        }
    )
    num_c, cat_c = select_features_by_groups(df, ["taxonomic", "genome_stats"], include_antibiotic=True)
    pre = build_preprocessor(num_c, cat_c, min_category_freq=2)
    X_tr = pre.fit_transform(df)
    assert not np.isnan(X_tr).any()

