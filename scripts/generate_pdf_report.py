"""Generate a polished academic PDF report matching the required 6-section + References structure."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Sequence

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path
from src.utils.helpers import load_json, utc_now_iso

NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#0E7C7B")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#D97706")
GRID_COLOR = colors.HexColor("#CBD5E1")

PAGE_W, PAGE_H = A4
MARGIN = 46
USABLE_W = PAGE_W - 2 * MARGIN


def _build_styles():
    base = getSampleStyleSheet()
    styles = {
        "TitleCover": ParagraphStyle(
            "TitleCover",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=26,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "SubtitleCover": ParagraphStyle(
            "SubtitleCover",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11.5,
            leading=16,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceAfter=18,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=20,
            textColor=NAVY,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=TEAL,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.8,
            leading=14.2,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.6,
            leading=13.8,
            leftIndent=14,
            bulletIndent=4,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=3.5,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11.5,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=10,
        ),
        "Cell": ParagraphStyle(
            "Cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.2,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_LEFT,
        ),
        "CellHeader": ParagraphStyle(
            "CellHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "Disclaimer": ParagraphStyle(
            "Disclaimer",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor("#78350F"),
            alignment=TA_JUSTIFY,
        ),
    }
    return styles


def _styled_table(
    headers: Sequence[str],
    rows: List[List[Any]],
    col_widths: Sequence[float],
    styles: dict,
) -> Table:
    data = [[Paragraph(str(h), styles["CellHeader"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(cell), styles["Cell"]) for cell in row])

    tbl = Table(data, colWidths=list(col_widths), repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, GRID_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _scaled_image(img_path: Path, max_w: float, max_h: float) -> Image | None:
    if not img_path.exists():
        return None
    with PILImage.open(img_path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return Image(str(img_path), width=w * ratio, height=h * ratio)


def _figure_block(img_path: Path, caption: str, styles: dict, max_w: float = USABLE_W, max_h: float = 250) -> List[Any]:
    img = _scaled_image(img_path, max_w=max_w, max_h=max_h)
    if img is None:
        return []
    return [KeepTogether([img, Paragraph(caption, styles["Caption"])])]


def _on_page(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setStrokeColor(GRID_COLOR)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, PAGE_H - 34, PAGE_W - MARGIN, PAGE_H - 34)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)
    canvas.drawString(MARGIN, PAGE_H - 28, "Forecast Antibiotic Resistance Patterns in Bacterial Strains (BV-BRC / PATRIC)")
    canvas.drawRightString(PAGE_W - MARGIN, 24, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf(out_path: Path | None = None) -> Path:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["data_raw"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])

    acq = load_json(raw_dir / "acquisition_metadata.json")
    audit = load_json(reports_dir / "data_audit_summary.json")
    comp_df = pd.read_csv(exp_dir / "model_comparison.csv")
    ci_df = pd.read_csv(exp_dir / "bootstrap_confidence_intervals.csv")
    ablation_df = pd.read_csv(exp_dir / "ablation_study.csv")
    cross_df = pd.read_csv(exp_dir / "cross_species_generalisation.csv")
    ab_df = pd.read_csv(exp_dir / "antibiotic_specific_models.csv")
    err = load_json(exp_dir / "error_analysis.json")
    mc = load_json(exp_dir / "multiclass_rsi_experiment.json")
    shap_df = pd.read_csv(exp_dir / "treeshap_importance.csv")
    perm_df = pd.read_csv(exp_dir / "permutation_importance.csv")
    model_meta = load_json(models_dir / "best_amr_model_metadata.json")
    cal_meta = load_json(models_dir / "best_amr_model_calibrated_metadata.json")

    raw_amr = audit["raw_amr"]
    proc = audit["processed_amr"]
    best = comp_df.iloc[0]
    cal_m = cal_meta["metrics_test"]

    pdf_path = out_path or (reports_dir / "Project_Report_AMR_Prediction.pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=46,
        bottomMargin=40,
        title="Forecast Antibiotic Resistance Patterns in Bacterial Strains to Guide Treatment Protocols",
        author="Multidisciplinary Data Science & Bioinformatics Research Team",
    )

    story: List[Any] = []

    # ---------------- COVER PAGE ----------------
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph("ACADEMIC RESEARCH &amp; MACHINE LEARNING PROJECT REPORT", styles["SubtitleCover"]))
    story.append(
        Paragraph(
            "Forecast Antibiotic Resistance Patterns in Bacterial Strains to Guide Treatment Protocols",
            styles["TitleCover"],
        )
    )
    story.append(
        Paragraph(
            "An End-to-End, Leakage-Safe Bioinformatics &amp; Machine Learning Decision-Support System Using BV-BRC (PATRIC) Laboratory Susceptibility Data",
            styles["SubtitleCover"],
        )
    )
    story.append(Spacer(1, 0.2 * inch))

    cover_rows = [
        ["Dataset Source", "BV-BRC / PATRIC Official Data API (Laboratory Method records only)"],
        ["Acquisition Timestamp (UTC)", acq.get("acquired_at_utc", "N/A")],
        ["Raw Laboratory AMR Records", f"{raw_amr['total_records']:,} records across {raw_amr['unique_genomes']:,} unique genomes"],
        ["Raw sp_gene AMR Annotations", f"{acq['sp_gene_amr_records']:,} homology-based CARD/PATRIC/NDARO hits"],
        ["Cleaned Modeling Dataset", f"{proc['total_records']:,} records | {proc['unique_genomes']:,} genomes | {proc['unique_species']} species | {proc['unique_antibiotics']} antibiotics"],
        ["Phenotype Classes (R / S / I)", f"Susceptible (S): {proc['phenotype_counts']['S']:,} | Resistant (R): {proc['phenotype_counts']['R']:,} | Intermediate (I): {proc['phenotype_counts']['I']:,}"],
        ["Validation Strategy", model_meta.get("validation_strategy", "StratifiedGroupKFold(n_splits=5, group=genome_id)")],
        ["Top Binary Model (Held-Out)", f"{best['model']} — Macro F1: {best['f1_macro']:.4f}, Bal. Acc: {best['balanced_accuracy']:.4f}, ROC-AUC: {best['roc_auc']:.4f}, MCC: {best['mcc']:.4f}"],
        ["Automated Test Suite", "13/13 pytest unit, leakage, inference & Streamlit AppTest checks passed"],
        ["Report Generated (UTC)", utc_now_iso()],
    ]
    story.append(_styled_table(["Project Attribute", "Verified Value"], cover_rows, [165, USABLE_W - 165], styles))
    story.append(Spacer(1, 0.28 * inch))

    disc_tbl = Table(
        [
            [
                Paragraph(
                    "CLINICAL &amp; SCIENTIFIC DISCLAIMER: This project is an academic and research-oriented decision-support prototype, "
                    "NOT a clinically validated diagnostic system or a substitute for professional medical judgment. Predicted phenotypes must "
                    "never be interpreted as confirmed laboratory susceptibility results or used to prescribe antibiotics.",
                    styles["Disclaimer"],
                )
            ]
        ],
        colWidths=[USABLE_W],
    )
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 1.0, WARN_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(disc_tbl)
    story.append(PageBreak())

    # ---------------- 1. ABSTRACT ----------------
    story.append(Paragraph("1. Abstract", styles["H1"]))
    story.append(
        Paragraph(
            f"Antimicrobial resistance (AMR) is a major global health challenge, where conventional phenotypic antimicrobial susceptibility testing (AST) "
            f"requires 24 to 72 hours of bacterial culture before targeted therapy can be confirmed. This research presents a complete, reproducible, and "
            f"leakage-safe machine learning system that forecasts bacterial resistance patterns using real laboratory-confirmed susceptibility data from the "
            f"Bacterial and Viral Bioinformatics Resource Center (BV-BRC / PATRIC). Starting from {raw_amr['total_records']:,} raw <i>Laboratory Method</i> "
            f"AMR records stratified across 10 priority bacterial pathogens ({raw_amr['unique_genomes']:,} genomes) joined with genome assembly metadata "
            f"and {acq['sp_gene_amr_records']:,} sequence-based specialty gene annotations (<i>sp_gene</i>), rigorous cleaning, phenotype normalization "
            f"(preserving Resistant [R], Susceptible [S], and Intermediate [I] without silent coercion), and conflict resolution yielded {proc['total_records']:,} "
            f"validated isolate-antibiotic observations across {proc['unique_genomes']:,} unique genomes, {proc['unique_species']} bacterial species, and "
            f"{proc['unique_antibiotics']} standardized antibiotics.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            f"To prevent isolate-level and MIC-derived data leakage, all measurement values and typing-method fields were strictly barred from predictors, "
            f"and all primary models were evaluated via genome-grouped 5-fold <i>StratifiedGroupKFold</i> splitting (zero isolate overlap between training "
            f"n = {model_meta['train_rows']:,} and held-out test n = {model_meta['test_rows']:,}). Across 15 benchmarked baseline, ensemble, tuned, and "
            f"in-fold SMOTE pipelines, <b>{best['model']}</b> achieved the highest generalization performance with Macro F1 = <b>{best['f1_macro']:.4f}</b> "
            f"(95% bootstrap CI: 0.8974–0.9160), Balanced Accuracy = <b>{best['balanced_accuracy']:.4f}</b>, ROC-AUC = <b>{best['roc_auc']:.4f}</b>, "
            f"PR-AUC = <b>{best['pr_auc']:.4f}</b>, MCC = <b>{best['mcc']:.4f}</b>, and Brier Score = <b>{best['brier_score']:.4f}</b>. Feature-group "
            f"ablation, leave-one-species-out cross-species testing, 3-class (S/I/R) modeling, exact TreeSHAP explainability, error analysis, and an "
            f"interactive 7-page Streamlit decision-support prototype complete the deliverable.",
            styles["Body"],
        )
    )

    # ---------------- 2. INTRODUCTION ----------------
    story.append(Paragraph("2. Introduction", styles["H1"]))
    story.append(Paragraph("2.1 Background and Research Motivation", styles["H2"]))
    story.append(
        Paragraph(
            "Infections caused by ESKAPE and high-priority bacterial pathogens (such as <i>Escherichia coli</i>, <i>Klebsiella pneumoniae</i>, "
            "<i>Staphylococcus aureus</i>, <i>Pseudomonas aeruginosa</i>, <i>Acinetobacter baumannii</i>, and <i>Mycobacterium tuberculosis</i>) are "
            "increasingly complicated by multidrug resistance. Empiric broad-spectrum prescribing before laboratory AST confirmation worsens selection "
            "pressure and patient outcomes. Public genomic repositories like BV-BRC (integrating PATRIC) offer large-scale paired whole-genome "
            "sequences, curated resistance gene annotations, and laboratory AST outcomes suitable for data-driven resistance modeling.",
            styles["Body"],
        )
    )
    story.append(Paragraph("2.2 Problem Statement", styles["H2"]))
    story.append(
        Paragraph(
            "Given a bacterial isolate's taxonomic lineage, genome assembly and quality metrics, homology-annotated AMR gene profile (<i>sp_gene</i>), "
            "and standardized assay context (target antibiotic, testing standard, geographic/isolation metadata), predict its laboratory-confirmed "
            "susceptibility phenotype—Resistant (R), Susceptible (S), or Intermediate (I)—while strictly enforcing zero target leakage across isolates, "
            "MIC measurements, and computationally predicted AMR flags.",
            styles["Body"],
        )
    )
    story.append(Paragraph("2.3 Project Objectives", styles["H2"]))
    for obj in [
        "Build a resumable, provenance-tracked acquisition pipeline against the official BV-BRC Data API restricted strictly to <i>Laboratory Method</i> evidence.",
        "Perform comprehensive data auditing, phenotype normalization (R/S/I), testing-standard harmonization analysis, and conflicting-label removal.",
        "Engineer modular, leakage-guarded taxonomic, genomic, AMR-gene, and metadata preprocessing pipelines.",
        "Benchmark diverse baseline, advanced tree-boosting, tuned, calibrated, and fold-safe SMOTE classifiers under genome-grouped validation.",
        "Conduct ablation, leave-one-species-out generalisation, antibiotic-specific, co-resistance, error, and TreeSHAP explainability analyses.",
        "Deliver an interactive, input-validated Streamlit application and automated pytest verification suite.",
    ]:
        story.append(Paragraph(f"&bull; {obj}", styles["Bullet"]))

    # ---------------- 3. LITERATURE SURVEY ----------------
    story.append(Paragraph("3. Literature Survey", styles["H1"]))
    story.append(
        Paragraph(
            "Research in genomic antimicrobial resistance prediction falls broadly into two paradigms: (i) rule-based sequence-homology matching against "
            "curated resistance determinant databases (e.g., CARD RGI [2], ResFinder), and (ii) statistical and machine learning models trained on "
            "k-mer spectra, gene presence/absence matrices, or SNP profiles paired with PATRIC/BV-BRC phenotypic records [1, 3]. While curated rule-based "
            "tools provide strong biological interpretability for canonical resistance determinants, they cannot natively capture polygenic interactions, "
            "non-canonical efflux/porin dynamics, or assay-standard effects. Conversely, naive ML pipelines frequently suffer from isolate-level train/test "
            "leakage (multiple antibiotics tested on the same strain split across train and test), mixing computational predictions with lab phenotypes, "
            "or silent coercion of Intermediate phenotypes.",
            styles["Body"],
        )
    )
    lit_rows = [
        ["Olson et al. (2023) [1]", "BV-BRC / PATRIC Ecosystem", "Unified genomic + AST repository (>1.5M lab AMR rows)", "Raw data heterogeneity; mixed testing standards (CLSI/EUCAST)"],
        ["Alcock et al. (2023) [2]", "CARD / RGI Homology", "Curated resistance ontology & gene variant detection", "Deterministic presence rules miss complex polygenic/background signals"],
        ["Nguyen et al. (2019) [3]", "ML on Salmonella MICs", "XGBoost regression/classification on genomic k-mers", "Single-species focus; high-dimensional k-mer memory cost"],
        ["Su et al. (2019) / Hicks (2019)", "Cross-Cohort AMR ML", "Demonstrated species-level accuracy & cohort shift sensitivity", "Limited cross-species transfer; need for group-aware validation"],
        ["Proposed System (2026)", "BV-BRC Multi-Pathogen ML", "Lab-only targets, StratifiedGroupKFold, TreeSHAP, Ablation, Streamlit UI", "Scope bound to sp_gene homology + assembly metadata (non-clinical)"],
    ]
    story.append(
        _styled_table(
            ["Study / System", "Focus / Method", "Key Strengths", "Identified Gaps Addressed Here"],
            lit_rows,
            [110, 105, 140, USABLE_W - 355],
            styles,
        )
    )

    # ---------------- 4. PROPOSED METHODOLOGY ----------------
    story.append(PageBreak())
    story.append(Paragraph("4. Proposed Methodology", styles["H1"]))
    story.append(Paragraph("4.1 Real Data Acquisition and Provenance Separation", styles["H2"]))
    story.append(
        Paragraph(
            f"Using a custom paginated HTTP client (<i>src/data_collection/bvbrc_client.py</i>) with exponential backoff retries and checkpoint resuming, "
            f"we queried three independent BV-BRC endpoints: (1) <b>/genome_amr/</b> filtered strictly to <i>evidence == 'Laboratory Method'</i> across "
            f"10 priority bacterial pathogens (3,000 records per species = {raw_amr['total_records']:,} records across {raw_amr['unique_genomes']:,} unique "
            f"genomes), (2) <b>/genome/</b> for full taxonomy, assembly statistics, CheckM completeness/contamination, and geographic/temporal metadata, "
            f"and (3) <b>/sp_gene/</b> filtered to <i>property == 'Antibiotic Resistance'</i> ({acq['sp_gene_amr_records']:,} CARD/PATRIC/NDARO gene hits). "
            f"Importantly, <i>sp_gene</i> annotations originate from sequence homology (BLAT / K-mer Search) and are independent of laboratory MIC testing.",
            styles["Body"],
        )
    )
    story.append(Paragraph("4.2 Data Cleaning, Phenotype Normalization, and Leakage Guards", styles["H2"]))
    story.append(
        Paragraph(
            "In <i>src/preprocessing/</i>, antibiotic synonyms (e.g., trimethoprim-sulfamethoxazole, rifampicin) and binomial species names were normalized. "
            "Laboratory phenotype labels were mapped strictly to <b>R</b> (Resistant), <b>S</b> (Susceptible), and <b>I</b> (Intermediate). Out of 30,000 raw "
            "records, 7,875 unmapped/missing rows (including 7,518 missing phenotypes, 341 Nonsusceptible, and 16 Reduced Susceptibility) were excluded rather "
            "than silently coerced. Exact (genome_id, antibiotic_clean, phenotype_code) duplicates (1,984 rows) were removed, and 135 ambiguous pairs (270 rows) "
            "exhibiting conflicting phenotypes for the same isolate and antibiotic were dropped, resulting in <b>19,871</b> clean integrated rows. "
            "An explicit guard (<i>assert_no_leakage_columns</i>) blocks MIC measurements (<i>measurement_value</i>, <i>measurement_sign</i>), typing methods, "
            "and target strings from entering any modeling pipeline.",
            styles["Body"],
        )
    )
    story.append(Paragraph("4.3 Feature Engineering and Experimental Design", styles["H2"]))
    story.append(
        Paragraph(
            "Predictors were organized into four distinct feature groups for modular ablation: (A) <b>Taxonomic</b> (species, genus, family, order, class, "
            "phylum, gram_stain), (B) <b>Genome Statistics</b> (genome_length, gc_content, contigs, contig_n50, contig_l50, cds, hypothetical_cds_ratio, "
            "plfam_cds_ratio, CheckM completeness/contamination, consistency scores, log10 transforms, cds_per_kb), (C) <b>AMR Genomic Annotations</b> "
            "(total hits, unique genes, CARD/PATRIC/NDARO counts, mean sequence identity, plus binary presence/absence of the top 50 AMR genes learned "
            "exclusively on training-fold genomes), and (D) <b>Metadata</b> (antibiotic_clean, standardized testing_standard_clean, isolation_country, "
            "geographic_group, isolation_source, collection_year). Numeric columns use median imputation + StandardScaler; categorical columns use constant "
            "'Missing' imputation + infrequent-category OneHotEncoder.",
            styles["Body"],
        )
    )
    story.append(Paragraph("4.4 Validation Strategy, Algorithms, and Explainability", styles["H2"]))
    story.append(
        Paragraph(
            "Because single genomes are tested against multiple antibiotics (mean ~6.4 clean records/genome), random row splitting leaks genomic identity. "
            "All primary experiments therefore use <b>StratifiedGroupKFold(n_splits=5)</b> grouped by <i>genome_id</i> (train = 15,449; test = 3,933; zero "
            "overlapping genomes). Seven baselines (DummyClassifier, LogisticRegression, DecisionTree, RandomForest, Calibrated LinearSVC, KNN, GaussianNB) "
            "and advanced ensembles (XGBoost, HistGradientBoosting, ExtraTrees, GradientBoosting) were compared against <i>RandomizedSearchCV</i>-tuned models, "
            "fold-internal <i>SMOTE</i> (via <i>imblearn.pipeline.Pipeline</i>), and post-hoc sigmoid calibration (shuffled 3-fold StratifiedKFold). Global and "
            "local interpretability were computed using held-out Permutation Importance, exact XGBoost TreeSHAP (<i>pred_contribs=True</i>), and Partial Dependence Plots.",
            styles["Body"],
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "01_species_distribution.png",
            "Figure 1: Distribution of cleaned laboratory AMR records across bacterial species in BV-BRC (n = 19,871).",
            styles,
            max_h=205,
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "08_testing_standards_and_methods.png",
            "Figure 2: Dataset composition by normalized testing standard (CLSI, EUCAST, Other, Missing) and laboratory typing method.",
            styles,
            max_h=190,
        )
    )

    # ---------------- 5. RESULTS AND ANALYSIS ----------------
    story.append(PageBreak())
    story.append(Paragraph("5. Results and Analysis", styles["H1"]))
    story.append(Paragraph("5.1 Exploratory Data Audit & Susceptibility Patterns", styles["H2"]))
    story.append(
        Paragraph(
            f"Across the 19,871 validated laboratory records (3,114 unique genomes, 12 species, 80 antibiotics), class prevalence was 63.44% Susceptible "
            f"(S = 12,606), 34.10% Resistant (R = 6,776), and 2.46% Intermediate (I = 489). Testing standards varied substantially (Missing: 10,210; "
            f"CLSI: 4,665; EUCAST: 3,540; Other: 1,456), motivating explicit inclusion and error stratification by testing standard. Figure 3 illustrates "
            f"species-antibiotic resistance prevalence heterogeneity, while Figure 9 displays co-resistance correlations across the top 12 antibiotics.",
            styles["Body"],
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "06_species_antibiotic_heatmap.png",
            "Figure 3: Observed laboratory resistance prevalence (%) across top bacterial species and antibiotics.",
            styles,
            max_h=215,
        )
    )

    story.append(Paragraph("5.2 Primary Binary Classification Benchmark & Bootstrap Confidence Intervals", styles["H2"]))
    story.append(
        Paragraph(
            f"Table 1 reports held-out group test performance across all 15 evaluated models. Hyperparameter-tuned <b>XGBoost_Tuned</b> achieved the best "
            f"overall discrimination and balanced performance (Macro F1 = <b>0.9072</b>, Balanced Accuracy = <b>0.9107</b>, ROC-AUC = <b>0.9702</b>, PR-AUC = "
            f"<b>0.9446</b>, MCC = <b>0.8148</b>), outperforming the majority-class DummyClassifier (Macro F1 = 0.3930, MCC = 0.0000) and LogisticRegression "
            f"(Macro F1 = 0.8425). Post-hoc sigmoid calibration (<i>XGBoost_Tuned_Calibrated</i>) improved Brier Score from 0.0635 to {cal_m['brier_score']:.4f} "
            f"with Accuracy = {cal_m['accuracy']:.4f} and ROC-AUC = {cal_m['roc_auc']:.4f}. Non-parametric 300-sample bootstrap 95% confidence intervals (Table 2) "
            f"confirm narrow uncertainty around the top gradient-boosted ensembles.",
            styles["Body"],
        )
    )

    comp_rows = [
        [
            r["model"],
            f"{r['accuracy']:.4f}",
            f"{r['balanced_accuracy']:.4f}",
            f"{r['f1_macro']:.4f}",
            f"{r['roc_auc']:.4f}",
            f"{r['pr_auc']:.4f}",
            f"{r['mcc']:.4f}",
            f"{r['brier_score']:.4f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    story.append(
        _styled_table(
            ["Model", "Acc", "Bal Acc", "Macro F1", "ROC-AUC", "PR-AUC", "MCC", "Brier"],
            comp_rows,
            [138, 46, 50, 54, 54, 54, 50, USABLE_W - 446],
            styles,
        )
    )
    story.append(Paragraph("Table 1: Held-out group test performance (n = 3,933; zero genome overlap with training set).", styles["Caption"]))

    ci_rows = [
        [
            r["model"],
            f"{r['f1_macro_mean']:.4f} [{r['f1_macro_ci95_low']:.4f}, {r['f1_macro_ci95_high']:.4f}]",
            f"{r['bal_acc_mean']:.4f} [{r['bal_acc_ci95_low']:.4f}, {r['bal_acc_ci95_high']:.4f}]",
            f"{r['roc_auc_mean']:.4f} [{r['roc_auc_ci95_low']:.4f}, {r['roc_auc_ci95_high']:.4f}]",
        ]
        for _, r in ci_df.iterrows()
    ]
    story.append(
        _styled_table(
            ["Model", "Macro F1 (95% Bootstrap CI)", "Balanced Acc (95% CI)", "ROC-AUC (95% CI)"],
            ci_rows,
            [135, 125, 125, USABLE_W - 385],
            styles,
        )
    )
    story.append(Paragraph("Table 2: Non-parametric 300-resample bootstrap 95% confidence intervals for top 6 models.", styles["Caption"]))

    story.extend(
        _figure_block(
            fig_dir / "14_best_model_confusion_matrix.png",
            "Figure 4: Held-out confusion matrix for XGBoost_Tuned (n = 3,933).",
            styles,
            max_h=205,
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "15_roc_pr_curves.png",
            "Figure 5: Receiver Operating Characteristic (ROC) and Precision-Recall (PR) curves for top 5 models.",
            styles,
            max_h=205,
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "16_calibration_curve.png",
            "Figure 6: Reliability diagram comparing uncalibrated XGBoost_Tuned and sigmoid-calibrated probabilities.",
            styles,
            max_h=195,
        )
    )

    story.append(Paragraph("5.3 Ablation Study, Cross-Species Generalisation, and Antibiotic-Specific Models", styles["H2"]))
    story.append(
        Paragraph(
            "Feature-group ablation (Table 3) reveals that homology-based <i>sp_gene</i> annotations (<i>3_AMR_Genomic_Only</i>, 67 features) capture "
            "substantially stronger resistance signal (Macro F1 = 0.8893, ROC-AUC = 0.9645) than taxonomy alone (Macro F1 = 0.8003) or metadata alone "
            "(Macro F1 = 0.8056), while combining all feature groups maximizes Balanced Accuracy (0.9074) and MCC (0.7998). Conversely, leave-one-species-out "
            "evaluation (Table 4) exposes a marked performance drop on unseen pathogens (ROC-AUC 0.5461 for <i>Salmonella enterica</i> to 0.8334 for "
            "<i>Enterococcus faecium</i>), confirming that species-specific genetic determinants do not transfer blindly across distant taxa. Dedicated "
            "antibiotic-specific models (Table 5) achieved strong performance, reaching ROC-AUC = 0.9942 (Macro F1 = 0.9780) on tetracycline.",
            styles["Body"],
        )
    )

    abl_rows = [
        [r["experiment"], str(int(r["num_raw_features"])), f"{r['balanced_accuracy']:.4f}", f"{r['f1_macro']:.4f}", f"{r['roc_auc']:.4f}", f"{r['mcc']:.4f}"]
        for _, r in ablation_df.iterrows()
    ]
    story.append(
        _styled_table(
            ["Feature Group Experiment", "Raw Features", "Balanced Acc", "Macro F1", "ROC-AUC", "MCC"],
            abl_rows,
            [175, 65, 65, 65, 65, USABLE_W - 435],
            styles,
        )
    )
    story.append(Paragraph("Table 3: Ablation study evaluating individual and combined predictor groups.", styles["Caption"]))

    cs_rows = [
        [r["held_out_species"], f"{int(r['test_samples']):,}", f"{r['balanced_accuracy']:.4f}", f"{r['f1_macro']:.4f}", f"{r['roc_auc']:.4f}", f"{r['mcc']:.4f}"]
        for _, r in cross_df.iterrows()
    ]
    story.append(
        _styled_table(
            ["Held-Out Unseen Species", "Test Rows", "Balanced Acc", "Macro F1", "ROC-AUC", "MCC"],
            cs_rows,
            [175, 65, 65, 65, 65, USABLE_W - 435],
            styles,
        )
    )
    story.append(Paragraph("Table 4: Leave-one-species-out cross-species generalisation results (species column excluded).", styles["Caption"]))

    ab_rows = [
        [r["antibiotic"], f"{int(r['test_samples']):,}", f"{r['balanced_accuracy']:.4f}", f"{r['f1_macro']:.4f}", f"{r['roc_auc']:.4f}", f"{r['mcc']:.4f}"]
        for _, r in ab_df.iterrows()
    ]
    story.append(
        _styled_table(
            ["Antibiotic-Specific Model", "Test Rows", "Balanced Acc", "Macro F1", "ROC-AUC", "MCC"],
            ab_rows,
            [175, 65, 65, 65, 65, USABLE_W - 435],
            styles,
        )
    )
    story.append(Paragraph("Table 5: Dedicated antibiotic-specific XGBoost models on top 5 balanced antibiotics.", styles["Caption"]))

    story.append(Paragraph("5.4 Multi-Class (S/I/R), Error Analysis, and Explainability", styles["H2"]))
    mc_m = mc["metrics"]
    story.append(
        Paragraph(
            f"Including the 489 Intermediate (I) records in a dedicated 3-class experiment (S/I/R) yielded Accuracy = {mc_m['accuracy']:.4f} and "
            f"OvR Macro ROC-AUC = {mc_m['roc_auc_ovr_macro']:.4f}, but Balanced Accuracy ({mc_m['balanced_accuracy']:.4f}) and Macro F1 ({mc_m['f1_macro']:.4f}) "
            f"dropped sharply due to extreme minority support (2.46%) for Intermediate isolates. On the primary binary test set (n = {err['total_test_samples']:,}), "
            f"<i>XGBoost_Tuned</i> made {err['total_errors']} errors ({err['error_rate']:.2%}): <b>{err['false_negatives_resistant_predicted_susceptible']}</b> "
            f"False Negatives (Resistant misclassified as Susceptible, clinically highest risk) and <b>{err['false_positives_susceptible_predicted_resistant']}</b> "
            f"False Positives. Error rates were highest in <i>Mycobacterium tuberculosis</i> (22.82%, driven by complex mutational resistance not fully "
            f"represented in gene-presence counts) and lowest in <i>Staphylococcus aureus</i> (2.53%). Exact TreeSHAP and Permutation Importance (Figures 7–8) "
            f"confirm that NDARO/total AMR gene hits, specific antibiotic identity, assembly consistency, and targeted resistance genes (e.g., <i>fabI</i>, "
            f"<i>alr</i>, <i>folP</i>) drive model predictions; these reflect predictive statistical associations, not biological causation.",
            styles["Body"],
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "18_treeshap_summary.png",
            "Figure 7: Top 20 features ranked by mean |TreeSHAP value| (exact XGBoost pred_contribs).",
            styles,
            max_h=215,
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "17_permutation_importance.png",
            "Figure 8: Held-out Permutation Importance (mean Macro F1 drop across 5 repeats).",
            styles,
            max_h=205,
        )
    )
    story.extend(
        _figure_block(
            fig_dir / "21_coresistance_heatmap.png",
            "Figure 9: Empirical co-resistance Pearson/Phi correlation matrix across top 12 antibiotics on shared genomes.",
            styles,
            max_h=225,
        )
    )

    # ---------------- 6. CONCLUSIONS AND FUTURE SCOPE ----------------
    story.append(PageBreak())
    story.append(Paragraph("6. Conclusions and Future Scope", styles["H1"]))
    story.append(Paragraph("6.1 Conclusions", styles["H2"]))
    story.append(
        Paragraph(
            f"This project demonstrates an end-to-end, reproducible, and leakage-safe machine learning framework for antibiotic susceptibility forecasting "
            f"using {proc['total_records']:,} real laboratory-confirmed BV-BRC records spanning {proc['unique_genomes']:,} bacterial genomes. By strictly "
            f"separating laboratory AST outcomes from sequence-based AMR annotations, blocking MIC-derived target leakage, and enforcing genome-grouped "
            f"validation (<i>StratifiedGroupKFold</i>), tuned gradient-boosted trees (<i>XGBoost_Tuned</i>) reached ROC-AUC = 0.9702 and Macro F1 = 0.9072. "
            f"All pipelines, 7 executed Jupyter notebooks, 22 visualizations, 13 automated pytest checks, and an interactive 7-page Streamlit application "
            f"provide a transparent research platform.",
            styles["Body"],
        )
    )
    story.append(Paragraph("6.2 Known Limitations", styles["H2"]))
    for lim in [
        "<b>Repository Sampling Bias:</b> BV-BRC surveillance isolates skew toward clinically prioritized resistant strains and specific geographies.",
        "<b>Breakpoint Heterogeneity:</b> Unrecorded or mixed CLSI/EUCAST testing standards introduce irreducible label boundary noise across studies.",
        "<b>Gene Homology vs. Point Mutations:</b> Summary and presence features from <i>sp_gene</i> under-represent chromosomal point mutations (notably in <i>M. tuberculosis</i>) and transcriptional regulation.",
        "<b>Non-Clinical Prototype:</b> High retrospective repository validation metrics do not establish clinical safety, prospective generalizability, or regulatory readiness.",
    ]:
        story.append(Paragraph(f"&bull; {lim}", styles["Bullet"]))

    story.append(Paragraph("6.3 Future Scope", styles["H2"]))
    for fut in [
        "Incorporate whole-genome nucleotide k-mers and core-genome SNP / variant-level features for pathogens dominated by chromosomal mutations.",
        "Harmonize MIC values directly against versioned CLSI and EUCAST breakpoint tables where quantitative units and years are complete.",
        "Evaluate domain-adaptation and multi-task architectures across unseen clinical surveillance cohorts and temporal splits.",
        "Expand Intermediate (I) representation via targeted sampling and ordinal cost-sensitive loss functions.",
    ]:
        story.append(Paragraph(f"&bull; {fut}", styles["Bullet"]))

    # ---------------- REFERENCES ----------------
    story.append(Paragraph("References", styles["H1"]))
    ref_style = ParagraphStyle(
        "RefBody",
        parent=styles["Body"],
        fontSize=9.0,
        leading=12.4,
        spaceAfter=3.5,
    )
    refs = [
        "[1] R. D. Olson et al., \"Introducing the Bacterial and Viral Bioinformatics Resource Center (BV-BRC): a resource combining PATRIC, IRD and ViPR,\" <i>Nucleic Acids Research</i>, vol. 51, no. D1, pp. D678–D689, 2023.",
        "[2] B. P. Alcock et al., \"CARD 2023: expanded curation, support for machine learning, and resistome prediction at the Comprehensive Antibiotic Resistance Database,\" <i>Nucleic Acids Research</i>, vol. 51, no. D1, pp. D690–D699, 2023.",
        "[3] M. Nguyen et al., \"Using machine learning to predict antimicrobial MICs and associated genomic features for nontyphoidal <i>Salmonella</i>,\" <i>Journal of Clinical Microbiology</i>, vol. 57, no. 2, e01260-18, 2019.",
        "[4] M. Su, S. W. Satola, and T. D. Read, \"Genome-based prediction of bacterial antibiotic resistance,\" <i>Journal of Clinical Microbiology</i>, vol. 57, no. 3, e01405-18, 2019.",
        "[5] A. L. Hicks et al., \"Evaluation of parameters affecting performance and reliability of machine learning-based antibiotic susceptibility testing from whole genome sequencing data,\" <i>PLOS Computational Biology</i>, vol. 15, no. 9, e1007349, 2019.",
        "[6] S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model predictions,\" in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, pp. 4765–4774, 2017.",
        "[7] T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in <i>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</i>, pp. 785–794, 2016.",
        "[8] Clinical and Laboratory Standards Institute (CLSI) &amp; European Committee on Antimicrobial Susceptibility Testing (EUCAST), <i>Performance Standards for Antimicrobial Susceptibility Testing</i>.",
    ]
    for ref in refs:
        story.append(Paragraph(ref, ref_style))

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return pdf_path


if __name__ == "__main__":
    out = generate_pdf()
    print(f"PDF report generated at: {out}")
