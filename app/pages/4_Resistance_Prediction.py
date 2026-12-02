"""Interactive Resistance Prediction page with input validation and local TreeSHAP explanation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction.inference import AMRPredictor
from src.utils.config import load_config, resolve_path

st.set_page_config(page_title="Resistance Prediction", page_icon="🧪", layout="wide")
st.title("🧪 Resistance Prediction (Research Prototype)")

st.warning(
    "Predicted phenotypes are **research estimates only**, NOT confirmed laboratory results, and must NOT guide clinical treatment."
)

cfg = load_config()
models_dir = resolve_path(cfg["paths"]["models_dir"])

if not (models_dir / "best_amr_model.joblib").exists():
    st.warning("Trained model not found. Run `python scripts/train_models.py` first.")
    st.stop()


@st.cache_resource
def get_predictor(m_dir: str) -> AMRPredictor:
    return AMRPredictor(m_dir, bundle_name="best_amr_model")


predictor = get_predictor(str(models_dir))
schema = predictor.schema

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    species = c1.selectbox("Bacterial Species", schema.get("species_options", ["Escherichia coli"]))
    antibiotic = c2.selectbox("Antibiotic", schema.get("antibiotic_options", ["ciprofloxacin"]))
    std = c3.selectbox("Testing Standard", schema.get("testing_standard_options", ["CLSI", "EUCAST", "Missing"]))

    provide_genomics = st.checkbox(
        "Provide genome assembly & annotation statistics (uncheck if unavailable — pipeline median imputer will apply)",
        value=True,
    )

    c4, c5, c6 = st.columns(3)
    genome_length = c4.number_input("Genome Length (bp)", min_value=100000, max_value=15000000, value=5000000, step=50000, disabled=not provide_genomics)
    gc_content = c5.number_input("GC Content (%)", min_value=10.0, max_value=90.0, value=50.8, step=0.1, disabled=not provide_genomics)
    contigs = c6.number_input("Contigs", min_value=1, max_value=5000, value=80, step=10, disabled=not provide_genomics)

    c7, c8, c9 = st.columns(3)
    cds = c7.number_input("Annotated CDS", min_value=100, max_value=15000, value=4600, step=100, disabled=not provide_genomics)
    checkm_comp = c8.number_input("CheckM Completeness (%)", min_value=0.0, max_value=100.0, value=99.0, step=0.5, disabled=not provide_genomics)
    amr_hits = c9.number_input("Total AMR Gene Hits (sp_gene)", min_value=0, max_value=500, value=45, step=1, disabled=not provide_genomics)

    selected_genes = st.multiselect(
        "Known AMR Genes Present (from sp_gene vocabulary)",
        options=schema.get("allowed_amr_genes", []),
    )
    submitted = st.form_submit_button("Predict Susceptibility Phenotype")

if submitted:
    payload = {
        "species_clean": species,
        "antibiotic_clean": antibiotic,
        "testing_standard_clean": std,
        "genome_length": genome_length if provide_genomics else None,
        "gc_content": gc_content if provide_genomics else None,
        "contigs": contigs if provide_genomics else None,
        "cds": cds if provide_genomics else None,
        "checkm_completeness": checkm_comp if provide_genomics else None,
        "amr_gene_total_hits": amr_hits if provide_genomics else None,
    }
    for g in schema.get("allowed_amr_genes", []):
        payload[f"amr_gene_{g}"] = 1 if g in selected_genes else 0

    try:
        res = predictor.predict_single(payload)
        for w in res["warnings"]:
            st.warning(w)
        if not provide_genomics:
            st.info("Genome assembly statistics were marked unavailable and handled via training-fold median imputation (confidence may be reduced).")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Phenotype", res["predicted_phenotype"])
        if res["probability_resistant"] is not None:
            r2.metric("P(Resistant)", f"{res['probability_resistant']:.3f}")
            r3.metric("P(Susceptible)", f"{res['probability_susceptible']:.3f}")
            r4.metric("Confidence", f"{res['confidence']:.3f}")
        st.caption(f"Model: `{res['model_name']}` | Saved: `{res['saved_at_utc']}`")

        contribs = res.get("top_shap_contributions", [])
        if contribs:
            st.subheader("Individual Prediction Explanation (Top TreeSHAP Contributors)")
            cdf = pd.DataFrame(contribs).iloc[::-1]
            cdf["Direction"] = np.where(cdf["shap_value"] >= 0, "Pushes Toward Resistant (R)", "Pushes Toward Susceptible (S)")
            fig = px.bar(
                cdf,
                x="shap_value",
                y="feature",
                color="Direction",
                orientation="h",
                color_discrete_map={
                    "Pushes Toward Resistant (R)": "#d62728",
                    "Pushes Toward Susceptible (S)": "#2ca02c",
                },
                title="Local Feature Contributions (log-odds TreeSHAP)",
            )
            st.plotly_chart(fig, use_container_width=True)
    except ValueError as exc:
        st.error(f"Input validation error: {exc}")
