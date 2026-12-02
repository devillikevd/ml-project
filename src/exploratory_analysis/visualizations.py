"""Publication-quality EDA visualizations saved to outputs/figures/."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger("amr_pipeline.visualizations")
sns.set_theme(style="whitegrid", context="notebook")


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path | str) -> List[Path]:
    """Generate and save all exploratory data analysis charts."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Species distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    top_sp = df["species_clean"].value_counts().head(15)
    sns.barplot(x=top_sp.values, y=top_sp.index, hue=top_sp.index, legend=False, palette="viridis", ax=ax)
    ax.set_title("Top 15 Bacterial Species by Laboratory AMR Records")
    ax.set_xlabel("Number of AMR Records")
    ax.set_ylabel("Bacterial Species")
    fig.tight_layout()
    p = out_dir / "01_species_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 2. Antibiotic distribution
    fig, ax = plt.subplots(figsize=(10, 7))
    top_ab = df["antibiotic_clean"].value_counts().head(20)
    sns.barplot(x=top_ab.values, y=top_ab.index, hue=top_ab.index, legend=False, palette="mako", ax=ax)
    ax.set_title("Top 20 Antibiotics by Laboratory AMR Records")
    ax.set_xlabel("Number of AMR Records")
    ax.set_ylabel("Antibiotic")
    fig.tight_layout()
    p = out_dir / "02_antibiotic_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 3. Phenotype class distribution (R, S, I)
    fig, ax = plt.subplots(figsize=(7, 5))
    pheno_counts = df["phenotype_code"].value_counts().reindex(["S", "R", "I"]).dropna()
    colors = {"S": "#2ca02c", "R": "#d62728", "I": "#ff7f0e"}
    ax.bar(pheno_counts.index, pheno_counts.values, color=[colors.get(k, "#1f77b4") for k in pheno_counts.index])
    for idx, val in enumerate(pheno_counts.values):
        ax.text(idx, val + max(pheno_counts.values) * 0.015, f"{int(val):,}", ha="center", fontweight="bold")
    ax.set_title("Susceptibility Phenotype Distribution (S / R / I)")
    ax.set_xlabel("Phenotype Code (S=Susceptible, R=Resistant, I=Intermediate)")
    ax.set_ylabel("Record Count")
    fig.tight_layout()
    p = out_dir / "03_phenotype_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 4. Resistance rate by species (top 12)
    top12_sp = df["species_clean"].value_counts().head(12).index
    sub_sp = df[df["species_clean"].isin(top12_sp)]
    sp_rates = (
        sub_sp.groupby("species_clean")["phenotype_code"]
        .apply(lambda s: (s == "R").mean() * 100)
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sp_rates.plot(kind="barh", color="#c0392b", ax=ax)
    ax.set_title("Resistance Prevalence (%) Across Top 12 Bacterial Species")
    ax.set_xlabel("Resistant Records (%)")
    ax.set_ylabel("Species")
    fig.tight_layout()
    p = out_dir / "04_resistance_by_species.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 5. Resistance rate by antibiotic (top 15)
    top15_ab = df["antibiotic_clean"].value_counts().head(15).index
    sub_ab = df[df["antibiotic_clean"].isin(top15_ab)]
    ab_rates = (
        sub_ab.groupby("antibiotic_clean")["phenotype_code"]
        .apply(lambda s: (s == "R").mean() * 100)
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ab_rates.plot(kind="barh", color="#8e44ad", ax=ax)
    ax.set_title("Resistance Prevalence (%) Across Top 15 Antibiotics")
    ax.set_xlabel("Resistant Records (%)")
    ax.set_ylabel("Antibiotic")
    fig.tight_layout()
    p = out_dir / "05_resistance_by_antibiotic.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 6. Species x Antibiotic Resistance Heatmap
    top8_sp = df["species_clean"].value_counts().head(8).index
    top10_ab = df["antibiotic_clean"].value_counts().head(10).index
    hm_df = df[df["species_clean"].isin(top8_sp) & df["antibiotic_clean"].isin(top10_ab)].copy()
    if not hm_df.empty:
        hm_df["is_r"] = (hm_df["phenotype_code"] == "R").astype(float)
        piv = hm_df.pivot_table(index="species_clean", columns="antibiotic_clean", values="is_r", aggfunc="mean") * 100
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, ax=ax, cbar_kws={"label": "Resistance %"})
        ax.set_title("Resistance Rate (%) Heatmap: Top Species vs Top Antibiotics")
        ax.set_xlabel("Antibiotic")
        ax.set_ylabel("Species")
        plt.xticks(rotation=35, ha="right")
        fig.tight_layout()
        p = out_dir / "06_species_antibiotic_heatmap.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    # 7. Missing-value distribution
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0].head(20)
    if not miss.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x=miss.values, y=miss.index, hue=miss.index, legend=False, palette="flare", ax=ax)
        ax.set_title("Top 20 Columns by Missing Value Percentage")
        ax.set_xlabel("Missing (%)")
        ax.set_ylabel("Column")
        fig.tight_layout()
        p = out_dir / "07_missing_values.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    # 8. Testing standards & lab methods
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if "testing_standard_clean" in df.columns:
        ts = df["testing_standard_clean"].value_counts().head(8)
        sns.barplot(x=ts.values, y=ts.index, hue=ts.index, legend=False, palette="crest", ax=axes[0])
        axes[0].set_title("Testing Standards")
        axes[0].set_xlabel("Records")
    if "laboratory_typing_method" in df.columns:
        lm = df["laboratory_typing_method"].fillna("Missing").value_counts().head(8)
        sns.barplot(x=lm.values, y=lm.index, hue=lm.index, legend=False, palette="magma", ax=axes[1])
        axes[1].set_title("Laboratory Typing Methods")
        axes[1].set_xlabel("Records")
    fig.suptitle("Dataset Composition by Testing Standard and Laboratory Method", y=1.02)
    fig.tight_layout()
    p = out_dir / "08_testing_standards_and_methods.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 9. Genomic features distribution (genome_length, gc_content)
    num_avail = [c for c in ["genome_length", "gc_content", "contigs", "checkm_completeness"] if c in df.columns and df[c].notna().sum() > 50]
    if num_avail:
        fig, axes = plt.subplots(1, min(len(num_avail), 3), figsize=(14, 4.5))
        if not isinstance(axes, np.ndarray):
            axes = [axes]
        for ax, col in zip(axes, num_avail[:3]):
            sub = df[[col, "phenotype_code"]].dropna()
            sub = sub[sub["phenotype_code"].isin(["R", "S"])]
            sns.boxplot(data=sub, x="phenotype_code", y=col, hue="phenotype_code", legend=False, palette={"R": "#d62728", "S": "#2ca02c"}, ax=ax)
            ax.set_title(f"{col} by Phenotype")
            ax.set_xlabel("Phenotype")
        fig.tight_layout()
        p = out_dir / "09_genomic_features_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    # 10. Correlation heatmap of numeric genomic features
    corr_cols = [
        c
        for c in [
            "genome_length",
            "gc_content",
            "contigs",
            "contig_n50",
            "cds",
            "hypothetical_cds_ratio",
            "plfam_cds_ratio",
            "checkm_completeness",
            "amr_gene_total_hits",
            "amr_unique_genes",
        ]
        if c in df.columns and df[c].notna().sum() > 50
    ]
    if len(corr_cols) >= 3:
        corr = df[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation Matrix of Numeric Genomic & AMR Annotation Features")
        plt.xticks(rotation=35, ha="right")
        fig.tight_layout()
        p = out_dir / "10_feature_correlations.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    # 11. Temporal & geographic distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if "collection_year" in df.columns and df["collection_year"].notna().sum() > 30:
        yr = df["collection_year"].dropna().astype(int).value_counts().sort_index()
        yr = yr[(yr.index >= 2000) & (yr.index <= 2026)]
        axes[0].plot(yr.index, yr.values, marker="o", color="#1f77b4")
        axes[0].set_title("Genome Completion / Collection Year Trend")
        axes[0].set_xlabel("Year")
        axes[0].set_ylabel("Records")
    if "isolation_country" in df.columns:
        ctry = df[df["isolation_country"] != "Missing"]["isolation_country"].value_counts().head(10)
        if not ctry.empty:
            sns.barplot(x=ctry.values, y=ctry.index, hue=ctry.index, legend=False, palette="Blues_d", ax=axes[1])
            axes[1].set_title("Top 10 Isolation Countries")
            axes[1].set_xlabel("Records")
    fig.tight_layout()
    p = out_dir / "11_temporal_and_geographic.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 12. MIC distribution (EDA only)
    if "mic_numeric_eda" in df.columns and df["mic_numeric_eda"].notna().sum() > 50:
        mic_df = df[["mic_numeric_eda", "phenotype_code"]].dropna()
        mic_df = mic_df[(mic_df["mic_numeric_eda"] > 0) & (mic_df["phenotype_code"].isin(["R", "S", "I"]))]
        if not mic_df.empty:
            mic_df["log2_mic"] = np.log2(mic_df["mic_numeric_eda"])
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.kdeplot(data=mic_df, x="log2_mic", hue="phenotype_code", common_norm=False, fill=True, alpha=0.35, ax=ax)
            ax.set_title("Log2(MIC) Distribution by Phenotype (EDA Only - Excluded from Predictors)")
            ax.set_xlabel("log2(MIC Value)")
            fig.tight_layout()
            p = out_dir / "12_mic_distribution.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            saved.append(p)

    logger.info("Generated %d EDA figures in %s", len(saved), out_dir)
    return saved

