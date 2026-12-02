"""Dataset Explorer page for filtering and inspecting processed BV-BRC AMR records."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path

st.set_page_config(page_title="Dataset Explorer", page_icon="🔎", layout="wide")
st.title("🔎 Dataset Explorer")

cfg = load_config()
data_path = resolve_path(cfg["paths"]["data_processed"]) / "amr_integrated.parquet"

if not data_path.exists():
    st.warning("Processed dataset not found. Run `python scripts/run_pipeline.py` first.")
    st.stop()


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


df = load_data(str(data_path))

with st.sidebar:
    st.header("Filter Isolates")
    species_sel = st.multiselect("Bacterial Species", sorted(df["species_clean"].unique()))
    ab_sel = st.multiselect("Antibiotic", sorted(df["antibiotic_clean"].unique()))
    pheno_sel = st.multiselect("Phenotype", ["R", "S", "I"], default=["R", "S", "I"])
    std_sel = st.multiselect(
        "Testing Standard",
        sorted(df["testing_standard_clean"].unique()) if "testing_standard_clean" in df.columns else [],
    )

filtered = df.copy()
if species_sel:
    filtered = filtered[filtered["species_clean"].isin(species_sel)]
if ab_sel:
    filtered = filtered[filtered["antibiotic_clean"].isin(ab_sel)]
if pheno_sel:
    filtered = filtered[filtered["phenotype_code"].isin(pheno_sel)]
if std_sel and "testing_standard_clean" in filtered.columns:
    filtered = filtered[filtered["testing_standard_clean"].isin(std_sel)]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Filtered Records", f"{len(filtered):,}")
c2.metric("Unique Genomes", f"{filtered['genome_id'].nunique():,}")
c3.metric("Species", f"{filtered['species_clean'].nunique()}")
c4.metric("Antibiotics", f"{filtered['antibiotic_clean'].nunique()}")

display_cols = [
    c
    for c in [
        "genome_id",
        "species_clean",
        "antibiotic_clean",
        "phenotype_code",
        "testing_standard_clean",
        "laboratory_typing_method",
        "genome_length",
        "gc_content",
        "amr_gene_total_hits",
        "isolation_country",
    ]
    if c in filtered.columns
]

st.dataframe(filtered[display_cols].head(500), use_container_width=True, hide_index=True)

csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Dataset (CSV)",
    data=csv_bytes,
    file_name="bvbrc_amr_filtered.csv",
    mime="text/csv",
)

