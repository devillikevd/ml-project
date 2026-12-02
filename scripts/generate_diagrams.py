"""Generate crisp publication-grade architecture, workflow, ablation, and error-analysis diagrams."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path


def _box(ax, x, y, w, h, title, subtitle, fc="#EFF6FF", ec="#1D4ED8", title_color="#1E3A8A"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.6, color="#334155")


def _arrow(ax, x1, y1, x2, y2, color="#475569"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.4, color=color)
    ax.add_patch(arr)


def make_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.955, "End-to-End System Architecture: BV-BRC Antibiotic Resistance Forecasting", ha="center", va="center", fontsize=12, fontweight="bold", color="#0F172A")

    # Row 1: Data Collection & Storage
    _box(ax, 0.03, 0.68, 0.27, 0.19, "1. BV-BRC Data API Client", "bvbrc_client.py | data_downloader.py\n30,000 Lab AMR + 3,838 Genomes + 444,911 sp_gene", fc="#ECFDF5", ec="#059669", title_color="#065F46")
    _box(ax, 0.36, 0.68, 0.28, 0.19, "2. Preprocessing & Phenotype Audit", "cleaning.py | phenotype_processing.py\nR/S/I mapping, deduplication, conflict removal", fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A")
    _box(ax, 0.70, 0.68, 0.27, 0.19, "3. Feature Engineering & Guards", "genomic_features.py | feature_pipeline.py\n4 groups + assert_no_leakage_columns()", fc="#F5F3FF", ec="#7C3AED", title_color="#5B21B6")

    _arrow(ax, 0.305, 0.775, 0.355, 0.775)
    _arrow(ax, 0.645, 0.775, 0.695, 0.775)

    # Row 2: Validation, Modeling, Evaluation
    _box(ax, 0.70, 0.37, 0.27, 0.19, "4. Group Splitting & Training", "StratifiedGroupKFold(group=genome_id)\n15 Models, RandomizedSearchCV, SMOTE-in-Fold", fc="#FFF7ED", ec="#EA580C", title_color="#9A3412")
    _box(ax, 0.36, 0.37, 0.28, 0.19, "5. Evaluation & Explainability", "metrics.py | error_analysis.py | explainability.py\nROC/PR, Bootstrap CIs, TreeSHAP, Ablation", fc="#FEF2F2", ec="#DC2626", title_color="#991B1B")
    _box(ax, 0.03, 0.37, 0.27, 0.19, "6. Model Registry & Validator", "model_registry.py | prediction_validator.py\nJoblib bundles, JSON schema, range checks", fc="#F0FDFA", ec="#0D9488", title_color="#115E59")

    _arrow(ax, 0.835, 0.67, 0.835, 0.57)
    _arrow(ax, 0.695, 0.465, 0.645, 0.465)
    _arrow(ax, 0.355, 0.465, 0.305, 0.465)

    # Row 3: Serving & Deliverables
    _box(ax, 0.03, 0.06, 0.44, 0.19, "7. Interactive Streamlit Application (app/)", "Home + 6 Pages: Explorer, EDA, Performance, Live Prediction + Local TreeSHAP", fc="#F8FAFC", ec="#334155", title_color="#0F172A")
    _box(ax, 0.53, 0.06, 0.44, 0.19, "8. Reproducible Deliverables & QA (tests/, notebooks/)", "13/13 Pytest + AppTest, 7 Executed Notebooks, 24 Figures, Research Reports", fc="#F8FAFC", ec="#334155", title_color="#0F172A")

    _arrow(ax, 0.165, 0.36, 0.20, 0.26)
    _arrow(ax, 0.50, 0.36, 0.72, 0.26)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_workflow_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "Leakage-Safe Data Filtering & Experimental Validation Workflow", ha="center", va="center", fontsize=12, fontweight="bold", color="#0F172A")

    steps = [
        (0.02, 0.55, 0.21, 0.27, "Raw BV-BRC Acquisition", "30,000 Lab AMR rows\n3,838 Genomes\n444,911 sp_gene hits", "#ECFDF5", "#059669"),
        (0.27, 0.55, 0.22, 0.27, "Audit & Conflict Drop", "-7,875 unmapped/missing\n-1,984 exact duplicates\n-270 conflicting pairs (135)", "#EFF6FF", "#2563EB"),
        (0.53, 0.55, 0.21, 0.27, "Clean Integrated Data", "19,871 validated rows\n3,114 Genomes | 12 Species\nS:12,606 | R:6,776 | I:489", "#F5F3FF", "#7C3AED"),
        (0.78, 0.55, 0.20, 0.27, "Group-Aware Split", "Binary R vs S (19,382)\nStratifiedGroupKFold (5x)\n0 overlapping genomes", "#FFF7ED", "#EA580C"),
    ]
    for x, y, w, h, t, s, fc, ec in steps:
        _box(ax, x, y, w, h, t, s, fc=fc, ec=ec, title_color="#0F172A")

    _arrow(ax, 0.235, 0.685, 0.265, 0.685)
    _arrow(ax, 0.495, 0.685, 0.525, 0.685)
    _arrow(ax, 0.745, 0.685, 0.775, 0.685)

    _box(ax, 0.04, 0.12, 0.28, 0.26, "Training Folds Only (n=15,449)", "Top-50 AMR gene vocab fit\nImputer + Scaler + OHE fit\nRandomizedSearchCV + SMOTE", fc="#FEFCE8", ec="#CA8A04", title_color="#713F12")
    _box(ax, 0.36, 0.12, 0.28, 0.26, "Held-Out Test Set (n=3,933)", "15 Models + Sigmoid Calibration\n300x Bootstrap 95% CIs\nError Analysis & TreeSHAP", fc="#FEF2F2", ec="#DC2626", title_color="#7F1D1D")
    _box(ax, 0.68, 0.12, 0.28, 0.26, "Research Generalisation Suites", "6-Group Feature Ablation\nLeave-One-Species-Out (4x)\nTop-5 Antibiotic + 3-Class S/I/R", fc="#F0FDFA", ec="#0D9488", title_color="#115E59")

    _arrow(ax, 0.88, 0.54, 0.18, 0.39)
    _arrow(ax, 0.325, 0.25, 0.355, 0.25)
    _arrow(ax, 0.645, 0.25, 0.675, 0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_ablation_and_cross_species_plot(exp_dir: Path, out_path: Path) -> None:
    abl = pd.read_csv(exp_dir / "ablation_study.csv")
    cs = pd.read_csv(exp_dir / "cross_species_generalisation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    y_pos = np.arange(len(abl))
    h = 0.36
    axes[0].barh(y_pos - h / 2, abl["f1_macro"], height=h, label="Macro F1", color="#2563EB")
    axes[0].barh(y_pos + h / 2, abl["roc_auc"], height=h, label="ROC-AUC", color="#0D9488")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(abl["experiment"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.5, 1.02)
    axes[0].set_xlabel("Score on Held-Out Test Set")
    axes[0].set_title("A. Feature-Group Ablation Study", pad=26)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8, frameon=False)
    axes[0].grid(axis="x", alpha=0.3)

    y2 = np.arange(len(cs))
    axes[1].barh(y2 - h / 2, cs["f1_macro"], height=h, label="Macro F1", color="#EA580C")
    axes[1].barh(y2 + h / 2, cs["roc_auc"], height=h, label="ROC-AUC", color="#7C3AED")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(cs["held_out_species"], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Score on Unseen Species")
    axes[1].set_title("B. Cross-Species Generalisation (Leave-One-Out)", pad=26)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8, frameon=False)
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_error_and_antibiotic_plot(exp_dir: Path, out_path: Path) -> None:
    err = json.loads((exp_dir / "error_analysis.json").read_text(encoding="utf-8"))
    ab = pd.read_csv(exp_dir / "antibiotic_specific_models.csv")

    sp_df = pd.DataFrame(err["by_species"])
    sp_df = sp_df[sp_df["samples"] >= 50].sort_values("error_rate", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    axes[0].barh(sp_df["species_clean"], sp_df["fn_rate"] * 100, label="False Negative Rate (R->S)", color="#DC2626")
    axes[0].barh(sp_df["species_clean"], sp_df["fp_rate"] * 100, left=sp_df["fn_rate"] * 100, label="False Positive Rate (S->R)", color="#F59E0B")
    axes[0].set_xlabel("Error Rate (%)")
    axes[0].set_title("A. Test Error Decomposition by Species (n >= 50)")
    axes[0].legend(loc="lower right", fontsize=7.5)
    axes[0].grid(axis="x", alpha=0.3)

    ab_s = ab.sort_values("roc_auc", ascending=True)
    y_a = np.arange(len(ab_s))
    h = 0.36
    axes[1].barh(y_a - h / 2, ab_s["f1_macro"], height=h, label="Macro F1", color="#059669")
    axes[1].barh(y_a + h / 2, ab_s["roc_auc"], height=h, label="ROC-AUC", color="#1D4ED8")
    axes[1].set_yticks(y_a)
    axes[1].set_yticklabels(ab_s["antibiotic"], fontsize=8.5)
    axes[1].set_xlim(0.6, 1.03)
    axes[1].set_xlabel("Score")
    axes[1].set_title("B. Antibiotic-Specific XGBoost Models")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    make_architecture_diagram(fig_dir / "00_system_architecture_diagram.png")
    make_workflow_diagram(fig_dir / "00_methodology_workflow_diagram.png")
    make_ablation_and_cross_species_plot(exp_dir, fig_dir / "23_ablation_and_cross_species.png")
    make_error_and_antibiotic_plot(exp_dir, fig_dir / "24_error_and_antibiotic_models.png")
    print("Generated 4 architecture, workflow, ablation, and error-analysis figures.")


if __name__ == "__main__":
    main()
