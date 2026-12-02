"""Research Insights page: Ablation, Cross-Species Generalisation, Co-Resistance, Error Analysis."""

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

st.set_page_config(page_title="Research Insights", page_icon="🔬", layout="wide")
st.title("🔬 Research Insights & Limitations")

cfg = load_config()
exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
figures_dir = resolve_path(cfg["paths"]["figures_dir"])

if (exp_dir / "ablation_study.csv").exists():
    st.subheader("Ablation Study: Feature Group Contributions")
    st.dataframe(pd.read_csv(exp_dir / "ablation_study.csv").round(4), use_container_width=True, hide_index=True)

if (exp_dir / "cross_species_generalisation.csv").exists():
    st.subheader("Cross-Species Generalisation (Leave-One-Species-Out)")
    st.dataframe(pd.read_csv(exp_dir / "cross_species_generalisation.csv").round(4), use_container_width=True, hide_index=True)

if (figures_dir / "21_coresistance_heatmap.png").exists():
    st.subheader("Observed Co-Resistance Correlation Matrix")
    st.image(str(figures_dir / "21_coresistance_heatmap.png"), width=750)

if (exp_dir / "error_analysis.json").exists():
    st.subheader("Error Analysis on Held-Out Test Set")
    err = json.loads((exp_dir / "error_analysis.json").read_text(encoding="utf-8"))
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Test Samples", f"{err['total_test_samples']:,}")
    e2.metric("Error Rate", f"{err['error_rate']:.2%}")
    e3.metric("False Negatives (R → S)", f"{err['false_negatives_resistant_predicted_susceptible']:,}")
    e4.metric("False Positives (S → R)", f"{err['false_positives_susceptible_predicted_resistant']:,}")

    if "by_species" in err:
        st.markdown("**Error Rates by Species**")
        st.dataframe(pd.DataFrame(err["by_species"]), use_container_width=True, hide_index=True)

st.subheader("About & Known Limitations")
st.markdown(
    """
    - **Repository Sampling Bias:** BV-BRC/PATRIC contains clinical and surveillance isolates skewed toward high-priority pathogens.
    - **Breakpoint Heterogeneity:** Records span CLSI, EUCAST, and unrecorded standards; differing MIC breakpoints can introduce label noise.
    - **Annotation Scope:** `sp_gene` captures known sequence-based AMR genes/variants (CARD/PATRIC/NDARO) but does not capture all regulatory mutations or expression levels.
    - **Intended Use:** Strictly academic and research decision-support; not clinically validated.
    """
)
