"""Home Dashboard for the Antibiotic Resistance Prediction System."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path

st.set_page_config(
    page_title="AMR Resistance Forecasting | BV-BRC",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Forecast Antibiotic Resistance Patterns in Bacterial Strains")
st.caption("Research & Decision-Support Prototype | Powered by Real BV-BRC (PATRIC) Laboratory Data")

st.warning(
    "**Disclaimer:** This application is an academic and research-oriented decision-support prototype. "
    "It is **NOT** a clinically validated diagnostic system and must **NEVER** be used as a substitute for "
    "professional medical judgment, laboratory susceptibility testing, or antibiotic prescribing."
)

cfg = load_config()
reports_dir = resolve_path(cfg["paths"]["reports_dir"])
exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
audit_path = reports_dir / "data_audit_summary.json"
comp_path = exp_dir / "model_comparison.csv"

if audit_path.exists():
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    proc = audit["processed_amr"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cleaned Lab Records", f"{proc['total_records']:,}")
    c2.metric("Unique Genomes", f"{proc['unique_genomes']:,}")
    c3.metric("Bacterial Species", f"{proc['unique_species']}")
    c4.metric("Antibiotics", f"{proc['unique_antibiotics']}")
    r_pct = proc["phenotype_proportions"].get("R", 0) * 100
    c5.metric("Resistant Rate (R)", f"{r_pct:.1f}%")
else:
    st.info("Run `python scripts/run_pipeline.py` to populate dataset statistics.")

st.divider()

col_left, col_right = st.columns([1.2, 1])
with col_left:
    st.subheader("Project Overview & Methodology")
    st.markdown(
        """
        - **Data Source:** Official BV-BRC Data API (`genome_amr` filtered strictly to `evidence == "Laboratory Method"`, joined with `genome` assembly/taxonomy metadata and `sp_gene` CARD/PATRIC/NDARO AMR annotations).
        - **Leakage Prevention:** MIC values, measurement signs, and typing methods are excluded from predictors. Train/test splits use `StratifiedGroupKFold` grouped by `genome_id` so no isolate ever spans training and evaluation sets.
        - **Phenotype Handling:** Preserves `Resistant (R)`, `Susceptible (S)`, and `Intermediate (I)` separately without coercing Intermediate labels.
        - **Explainability:** Exact XGBoost TreeSHAP and held-out Permutation Importance.
        """
    )

with col_right:
    st.subheader("Model Status")
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        best = comp_df.iloc[0]
        st.success(f"**Top Performing Model:** `{best['model']}`")
        m1, m2, m3 = st.columns(3)
        m1.metric("Macro F1", f"{best['f1_macro']:.4f}")
        m2.metric("Balanced Acc", f"{best['balanced_accuracy']:.4f}")
        m3.metric("ROC-AUC", f"{best.get('roc_auc', float('nan')):.4f}")
        st.dataframe(
            comp_df[["model", "f1_macro", "balanced_accuracy", "roc_auc", "mcc"]].head(5).round(4),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run `python scripts/train_models.py` to train and evaluate models.")

