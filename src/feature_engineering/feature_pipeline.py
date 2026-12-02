"""Reusable scikit-learn preprocessing & feature selection pipelines."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering.metadata_features import (
    AMR_GENOMIC_NUM_FEATURES,
    GENOME_STATS_NUM_FEATURES,
    METADATA_CAT_FEATURES,
    METADATA_NUM_FEATURES,
    TAXONOMIC_CAT_FEATURES,
    assert_no_leakage_columns,
)


def select_features_by_groups(
    df: pd.DataFrame,
    groups: Sequence[str],
    include_antibiotic: bool = True,
    exclude_species: bool = False,
) -> Tuple[List[str], List[str]]:
    """Return (numeric_cols, categorical_cols) available in df for the requested feature groups."""
    num_cols: List[str] = []
    cat_cols: List[str] = []

    if "taxonomic" in groups:
        for c in TAXONOMIC_CAT_FEATURES:
            if exclude_species and c == "species_clean":
                continue
            if c in df.columns:
                cat_cols.append(c)

    if "genome_stats" in groups:
        for c in GENOME_STATS_NUM_FEATURES:
            if c in df.columns:
                num_cols.append(c)

    if "amr_genomic" in groups:
        for c in AMR_GENOMIC_NUM_FEATURES:
            if c in df.columns:
                num_cols.append(c)
        gene_cols = sorted(c for c in df.columns if c.startswith("amr_gene_"))
        num_cols.extend(gene_cols)

    if "metadata" in groups:
        for c in METADATA_CAT_FEATURES:
            if not include_antibiotic and c == "antibiotic_clean":
                continue
            if c in df.columns:
                cat_cols.append(c)
        for c in METADATA_NUM_FEATURES:
            if c in df.columns:
                num_cols.append(c)
    elif include_antibiotic and "antibiotic_clean" in df.columns:
        cat_cols.append("antibiotic_clean")

    # Deduplicate while preserving order
    num_cols = list(dict.fromkeys(num_cols))
    cat_cols = list(dict.fromkeys(cat_cols))
    assert_no_leakage_columns(num_cols + cat_cols)
    return num_cols, cat_cols


def build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    min_category_freq: int = 10,
) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for numeric and categorical features."""
    assert_no_leakage_columns(list(numeric_cols) + list(categorical_cols))

    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, list(numeric_cols)))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_category_freq,
                        sparse_output=False,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, list(categorical_cols)))

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)

