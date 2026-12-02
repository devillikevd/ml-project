"""Explainability page showing Permutation Importance, TreeSHAP, PDPs, and Feature Dictionary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path

st.set_page_config(page_title="Explainability", page_icon="🧠", layout="wide")
st.title("🧠 Model Explainability & Feature Importance")

st.info(
    "**Scientific Note:** Feature importance, Partial Dependence Plots, and TreeSHAP values measure predictive association within the model, "
    "NOT biological causation."
)

cfg = load_config()
exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
figures_dir = resolve_path(cfg["paths"]["figures_dir"])

c1, c2 = st.columns(2)
if (figures_dir / "18_treeshap_summary.png").exists():
    c1.image(str(figures_dir / "18_treeshap_summary.png"), caption="Global Exact TreeSHAP Importance", use_container_width=True)
if (figures_dir / "17_permutation_importance.png").exists():
    c2.image(str(figures_dir / "17_permutation_importance.png"), caption="Permutation Importance (F1-Macro Drop)", use_container_width=True)

if (figures_dir / "22_partial_dependence.png").exists():
    st.subheader("Partial Dependence Plots (Key Numerical Genomic Features)")
    st.image(str(figures_dir / "22_partial_dependence.png"), use_container_width=True)

if (exp_dir / "treeshap_importance.csv").exists():
    st.subheader("Top 25 Features by Mean |TreeSHAP|")
    st.dataframe(pd.read_csv(exp_dir / "treeshap_importance.csv").head(25).round(5), use_container_width=True, hide_index=True)

if (exp_dir / "feature_dictionary.json").exists():
    st.subheader("Feature Dictionary & Provenance")
    fd = json.loads((exp_dir / "feature_dictionary.json").read_text(encoding="utf-8"))
    st.dataframe(pd.DataFrame(fd), use_container_width=True, hide_index=True)
