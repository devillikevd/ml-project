"""Exploratory Data Analysis page with interactive Plotly and saved EDA figures."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path

st.set_page_config(page_title="Exploratory Analysis", page_icon="📊", layout="wide")
st.title("📊 Exploratory Data Analysis")

cfg = load_config()
data_path = resolve_path(cfg["paths"]["data_processed"]) / "amr_integrated.parquet"
figures_dir = resolve_path(cfg["paths"]["figures_dir"])

if not data_path.exists():
    st.warning("Processed dataset not found. Run `python scripts/run_pipeline.py` first.")
    st.stop()


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


df = load_data(str(data_path))

col1, col2 = st.columns(2)
with col1:
    pheno_df = df["phenotype_code"].value_counts().reset_index()
    pheno_df.columns = ["Phenotype", "Count"]
    fig1 = px.bar(
        pheno_df,
        x="Phenotype",
        y="Count",
        color="Phenotype",
        color_discrete_map={"S": "#2ca02c", "R": "#d62728", "I": "#ff7f0e"},
        title="Laboratory Phenotype Distribution (S / R / I)",
    )
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    top_sp = df["species_clean"].value_counts().head(10).index
    sp_pheno = df[df["species_clean"].isin(top_sp)].groupby(["species_clean", "phenotype_code"]).size().reset_index(name="Count")
    fig2 = px.bar(
        sp_pheno,
        y="species_clean",
        x="Count",
        color="phenotype_code",
        orientation="h",
        color_discrete_map={"S": "#2ca02c", "R": "#d62728", "I": "#ff7f0e"},
        title="Phenotype Breakdown Across Top 10 Species",
    )
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Generated Publication Figures")
eda_figs = sorted(figures_dir.glob("0*.png")) + sorted(figures_dir.glob("1[0-2]_*.png"))
if eda_figs:
    cols = st.columns(2)
    for idx, fig_path in enumerate(eda_figs):
        with cols[idx % 2]:
            st.image(str(fig_path), caption=fig_path.stem.replace("_", " ").title(), use_container_width=True)
else:
    st.info("No EDA figures found in outputs/figures/.")

