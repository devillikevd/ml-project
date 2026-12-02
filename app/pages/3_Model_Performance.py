"""Model Performance page displaying metrics, curves, confusion matrices, and calibration."""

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

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")
st.title("📈 Model Performance & Validation")

cfg = load_config()
exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
figures_dir = resolve_path(cfg["paths"]["figures_dir"])

comp_path = exp_dir / "model_comparison.csv"
if not comp_path.exists():
    st.warning("Model results not found. Run `python scripts/train_models.py` first.")
    st.stop()

comp_df = pd.read_csv(comp_path)
st.subheader("Held-Out Group Test Set Comparison (StratifiedGroupKFold by genome_id)")
st.dataframe(comp_df.round(4), use_container_width=True, hide_index=True)

ci_path = exp_dir / "bootstrap_confidence_intervals.csv"
if ci_path.exists():
    st.subheader("95% Bootstrap Confidence Intervals (300 Resamples)")
    st.dataframe(pd.read_csv(ci_path).round(4), use_container_width=True, hide_index=True)

c1, c2 = st.columns(2)
for p_name, col in [("13_model_comparison.png", c1), ("14_best_model_confusion_matrix.png", c2)]:
    p = figures_dir / p_name
    if p.exists():
        col.image(str(p), use_container_width=True)

c3, c4 = st.columns(2)
for p_name, col in [("15_roc_pr_curves.png", c3), ("16_calibration_curve.png", c4)]:
    p = figures_dir / p_name
    if p.exists():
        col.image(str(p), use_container_width=True)

if (figures_dir / "20_threshold_analysis.png").exists():
    st.subheader("Decision Threshold Sensitivity Analysis")
    st.image(str(figures_dir / "20_threshold_analysis.png"), width=750)

ab_path = exp_dir / "antibiotic_specific_models.csv"
if ab_path.exists():
    st.subheader("Antibiotic-Specific Models (Top 5 Antibiotics)")
    st.dataframe(pd.read_csv(ab_path).round(4), use_container_width=True, hide_index=True)

mc_path = exp_dir / "multiclass_rsi_experiment.json"
if mc_path.exists():
    mc = json.loads(mc_path.read_text(encoding="utf-8"))
    st.subheader("3-Class (S / I / R) Experiment")
    st.json(mc)
    mc_fig = figures_dir / "19_multiclass_confusion_matrix.png"
    if mc_fig.exists():
        st.image(str(mc_fig), width=550)
