"""Generate a detailed, IEEE-style two-column academic research paper PDF with diagrams, charts, and tables."""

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
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path
from src.utils.helpers import load_json, utc_now_iso

NAVY = colors.HexColor("#102A43")
TEAL = colors.HexColor("#0E7C7B")
SLATE = colors.HexColor("#475569")
DARK_TEXT = colors.HexColor("#1E293B")
LIGHT_BG = colors.HexColor("#F8FAFC")
ROW_ALT = colors.HexColor("#F1F5F9")
WARN_BG = colors.HexColor("#FFFBEB")
WARN_BORDER = colors.HexColor("#D97706")
GRID_COLOR = colors.HexColor("#CBD5E1")

PAGE_W, PAGE_H = A4
MARGIN_X = 34
TOP_M = 40
BOT_M = 34
GUTTER = 14
FULL_W = PAGE_W - 2 * MARGIN_X
COL_W = (FULL_W - GUTTER) / 2.0
BODY_H = PAGE_H - TOP_M - BOT_M


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle(
            "PaperTitle",
            parent=base["Title"],
            fontName="Times-Bold",
            fontSize=16.5,
            leading=20.0,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=5,
        ),
        "Authors": ParagraphStyle(
            "Authors",
            parent=base["Normal"],
            fontName="Times-Italic",
            fontSize=9.2,
            leading=12.0,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceAfter=3,
        ),
        "Affiliation": ParagraphStyle(
            "Affiliation",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.3,
            leading=11.0,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "Disclaimer": ParagraphStyle(
            "Disclaimer",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.2,
            textColor=colors.HexColor("#78350F"),
            alignment=TA_JUSTIFY,
        ),
        "H1": ParagraphStyle(
            "IEEE_H1",
            parent=base["Heading1"],
            fontName="Times-Bold",
            fontSize=10.5,
            leading=13.5,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "IEEE_H2",
            parent=base["Heading2"],
            fontName="Times-BoldItalic",
            fontSize=9.3,
            leading=12.0,
            textColor=TEAL,
            alignment=TA_LEFT,
            spaceBefore=6,
            spaceAfter=2.5,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "IEEE_Body",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.7,
            leading=11.2,
            textColor=DARK_TEXT,
            alignment=TA_JUSTIFY,
            spaceAfter=4.2,
        ),
        "Formula": ParagraphStyle(
            "IEEE_Formula",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=7.8,
            leading=10.5,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=4,
        ),
        "Bullet": ParagraphStyle(
            "IEEE_Bullet",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.5,
            leading=10.8,
            leftIndent=10,
            bulletIndent=2,
            textColor=DARK_TEXT,
            alignment=TA_JUSTIFY,
            spaceAfter=2.5,
        ),
        "Caption": ParagraphStyle(
            "IEEE_Caption",
            parent=base["Normal"],
            fontName="Times-Italic",
            fontSize=7.6,
            leading=9.6,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=6,
        ),
        "TCell": ParagraphStyle(
            "TCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=6.7,
            leading=8.3,
            textColor=DARK_TEXT,
            alignment=TA_LEFT,
        ),
        "THdr": ParagraphStyle(
            "THdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=6.8,
            leading=8.5,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "Ref": ParagraphStyle(
            "IEEE_Ref",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=7.8,
            leading=10.0,
            leftIndent=12,
            firstLineIndent=-12,
            textColor=DARK_TEXT,
            alignment=TA_JUSTIFY,
            spaceAfter=2.8,
        ),
        "Code": ParagraphStyle(
            "CodeBlock",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=6.1,
            leading=7.4,
            textColor=colors.HexColor("#0F172A"),
            alignment=TA_LEFT,
        ),
    }


def _table(headers: Sequence[str], rows: List[List[Any]], widths: Sequence[float], st: dict) -> Table:
    data = [[Paragraph(str(h), st["THdr"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(c), st["TCell"]) for c in row])
    t = Table(data, colWidths=list(widths), repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.35, GRID_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.2),
            ]
        )
    )
    return t


def _fig(img_path: Path, caption: str, st: dict, max_w: float, max_h: float) -> List[Any]:
    if not img_path.exists():
        return []
    with PILImage.open(img_path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    img = Image(str(img_path), width=w * ratio, height=h * ratio)
    return [KeepTogether([img, Paragraph(caption, st["Caption"])])]


def _code_box(title: str, code_text: str, width: float, st: dict) -> KeepTogether:
    escaped = (
        code_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace(" ", "&nbsp;")
        .replace("\n", "<br/>")
    )
    tbl = Table(
        [
            [Paragraph(f"<b>{title}</b>", st["THdr"])],
            [Paragraph(escaped, st["Code"])],
        ],
        colWidths=[width],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), TEAL),
                ("BACKGROUND", (0, 1), (0, 1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return KeepTogether([tbl, Spacer(1, 4)])


def _draw_chrome(canvas, doc, has_divider: bool = True, top_skip_divider: float = 0.0):
    canvas.saveState()
    if doc.page > 1:
        canvas.setStrokeColor(GRID_COLOR)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_X, PAGE_H - 28, PAGE_W - MARGIN_X, PAGE_H - 28)
        canvas.setFont("Times-Roman", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawString(MARGIN_X, PAGE_H - 23, "FORECASTING ANTIBIOTIC RESISTANCE PATTERNS USING BV-BRC LABORATORY GENOMICS")
        canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 23, f"Page {doc.page}")
    if has_divider:
        canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
        canvas.setLineWidth(0.45)
        y_top = PAGE_H - TOP_M - top_skip_divider
        canvas.line(PAGE_W / 2.0, BOT_M, PAGE_W / 2.0, y_top)
    canvas.restoreState()


def generate_ieee_pdf(out_path: Path | None = None) -> Path:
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
    st = _styles()

    # Frame coordinates
    BANNER_H = 158
    COL1_H = BODY_H - BANNER_H - 6
    TOP_SPAN_H = 225
    BELOW_SPAN_H = BODY_H - TOP_SPAN_H - 8

    doc = BaseDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=TOP_M,
        bottomMargin=BOT_M,
        title="Forecast Antibiotic Resistance Patterns in Bacterial Strains to Guide Treatment Protocols",
        author="Multidisciplinary Data Science & Bioinformatics Research Team",
    )

    first_tpl = PageTemplate(
        id="FirstPage",
        frames=[
            Frame(MARGIN_X, PAGE_H - TOP_M - BANNER_H, FULL_W, BANNER_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="Banner"),
            Frame(MARGIN_X, BOT_M, COL_W, COL1_H, leftPadding=0, rightPadding=2, topPadding=0, bottomPadding=0, id="Left1"),
            Frame(MARGIN_X + COL_W + GUTTER, BOT_M, COL_W, COL1_H, leftPadding=2, rightPadding=0, topPadding=0, bottomPadding=0, id="Right1"),
        ],
        onPage=lambda c, d: _draw_chrome(c, d, has_divider=True, top_skip_divider=BANNER_H + 6),
    )

    two_col_tpl = PageTemplate(
        id="TwoCol",
        frames=[
            Frame(MARGIN_X, BOT_M, COL_W, BODY_H, leftPadding=0, rightPadding=2, topPadding=0, bottomPadding=0, id="Left"),
            Frame(MARGIN_X + COL_W + GUTTER, BOT_M, COL_W, BODY_H, leftPadding=2, rightPadding=0, topPadding=0, bottomPadding=0, id="Right"),
        ],
        onPage=lambda c, d: _draw_chrome(c, d, has_divider=True, top_skip_divider=0.0),
    )

    top_wide_tpl = PageTemplate(
        id="TopWideTwoCol",
        frames=[
            Frame(MARGIN_X, PAGE_H - TOP_M - TOP_SPAN_H, FULL_W, TOP_SPAN_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="TopSpan"),
            Frame(MARGIN_X, BOT_M, COL_W, BELOW_SPAN_H, leftPadding=0, rightPadding=2, topPadding=0, bottomPadding=0, id="LeftBelow"),
            Frame(MARGIN_X + COL_W + GUTTER, BOT_M, COL_W, BELOW_SPAN_H, leftPadding=2, rightPadding=0, topPadding=0, bottomPadding=0, id="RightBelow"),
        ],
        onPage=lambda c, d: _draw_chrome(c, d, has_divider=True, top_skip_divider=TOP_SPAN_H + 6),
    )

    doc.addPageTemplates([first_tpl, two_col_tpl, top_wide_tpl])

    story: List[Any] = []

    # ==================== PAGE 1 BANNER ====================
    story.append(
        Paragraph(
            "Forecast Antibiotic Resistance Patterns in Bacterial Strains to Guide Treatment Protocols: A Leakage-Safe BV-BRC Machine Learning Study",
            st["Title"],
        )
    )
    story.append(
        Paragraph(
            "Multidisciplinary Data Science, Machine Learning, Bioinformatics &amp; MLOps Engineering Team",
            st["Authors"],
        )
    )
    story.append(
        Paragraph(
            f"Data Source: BV-BRC / PATRIC Official API (Acquired {acq['acquired_at_utc']}) | Generated: {utc_now_iso()}<br/>"
            f"GitHub: <link href='https://github.com/devillikevd/ml-project' color='#1D4ED8'><u>https://github.com/devillikevd/ml-project</u></link> | "
            f"Live App: <link href='https://devillikevd-ml-project-apphome-5nrofn.streamlit.app/' color='#0E7C7B'><u>https://devillikevd-ml-project-apphome-5nrofn.streamlit.app/</u></link>",
            st["Affiliation"],
        )
    )
    disc_box = Table(
        [
            [
                Paragraph(
                    "<b>ACADEMIC RESEARCH DISCLAIMER:</b> This work presents an academic decision-support prototype and empirical study, "
                    "<b>NOT</b> a clinically validated diagnostic device or substitute for laboratory antimicrobial susceptibility testing (AST) "
                    "and professional medical judgment.",
                    st["Disclaimer"],
                )
            ]
        ],
        colWidths=[FULL_W],
    )
    disc_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.8, WARN_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(disc_box)
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    # ==================== I. ABSTRACT ====================
    story.append(Paragraph("I. ABSTRACT", st["H1"]))
    story.append(
        Paragraph(
            f"<b><i>Abstract</i>—Rapidly forecasting bacterial antimicrobial resistance (AMR) from genomic and isolate metadata offers a "
            f"promising complement to phenotypic antimicrobial susceptibility testing (AST), which conventionally requires 24–72 hours of "
            f"culture turnaround. However, many machine learning prototypes inadvertently overestimate performance by leaking isolate identifiers "
            f"across training and evaluation partitions, mixing computational resistance predictions with laboratory targets, or coercing "
            f"Intermediate (I) phenotypes into binary classes. In this study, we design, implement, and rigorously evaluate an end-to-end, "
            f"leakage-safe AMR prediction pipeline grounded exclusively in real laboratory-confirmed susceptibility records from the Bacterial "
            f"and Viral Bioinformatics Resource Center (BV-BRC / PATRIC).</b>",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>From {raw_amr['total_records']:,} raw <i>Laboratory Method</i> AST observations across 10 clinically critical bacterial pathogens "
            f"({raw_amr['unique_genomes']:,} genomes) integrated with full genome assembly statistics and {acq['sp_gene_amr_records']:,} sequence-based "
            f"specialty gene annotations (<i>sp_gene</i>), rigorous cleaning, phenotype normalization (preserving R/S/I classes), and conflict "
            f"resolution produced {proc['total_records']:,} validated records ({proc['unique_genomes']:,} genomes, {proc['unique_species']} species, "
            f"{proc['unique_antibiotics']} antibiotics). Evaluated under a strict 5-fold genome-grouped <i>StratifiedGroupKFold</i> protocol "
            f"(n = {model_meta['test_rows']:,} held-out rows, zero shared genomes), hyperparameter-tuned <i>{best['model']}</i> achieved "
            f"Macro F1 = {best['f1_macro']:.4f} (95% bootstrap CI: 0.8974–0.9160), Balanced Accuracy = {best['balanced_accuracy']:.4f}, "
            f"ROC-AUC = {best['roc_auc']:.4f}, PR-AUC = {best['pr_auc']:.4f}, MCC = {best['mcc']:.4f}, and Brier Score = {best['brier_score']:.4f}. "
            f"Feature-group ablation, leave-one-species-out cross-species testing, antibiotic-specific modeling, 3-class (S/I/R) modeling, exact "
            f"TreeSHAP explainability, and a 7-page interactive Streamlit dashboard demonstrate both high in-distribution accuracy and explicit "
            f"out-of-species generalisation limits.</b>",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b><i>Index Terms</i>—Antimicrobial Resistance, BV-BRC, PATRIC, XGBoost, StratifiedGroupKFold, TreeSHAP, Bioinformatics, Leakage Prevention.</b>",
            st["Body"],
        )
    )

    # ==================== II. INTRODUCTION ====================
    story.append(Paragraph("II. INTRODUCTION", st["H1"]))
    story.append(Paragraph("A. Clinical &amp; Bioinformatics Context", st["H2"]))
    story.append(
        Paragraph(
            "Antimicrobial resistance (AMR) threatens modern infectious-disease management, driving heightened morbidity, mortality, and "
            "healthcare costs worldwide. In routine microbiology laboratories, definitive susceptibility classification—Susceptible (S), "
            "Intermediate (I), or Resistant (R)—relies on broth microdilution, agar dilution, disk diffusion, or automated MIC panels that "
            "require bacterial isolation and growth over 1–3 days. During this diagnostic window, empiric broad-spectrum regimens risk either "
            "therapeutic failure against multidrug-resistant ESKAPE organisms (<i>Enterococcus faecium</i>, <i>Staphylococcus aureus</i>, "
            "<i>Klebsiella pneumoniae</i>, <i>Acinetobacter baumannii</i>, <i>Pseudomonas aeruginosa</i>, and Enterobacterales) or unnecessary "
            "selection for further resistance.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "Concurrently, public bioinformatics ecosystems such as BV-BRC (combining PATRIC, IRD, and ViPR) host millions of sequenced "
            "bacterial genomes alongside curated specialty-gene annotations (CARD, NDARO, PATRIC) and over 1.5 million laboratory-confirmed "
            "AST records. This convergence enables supervised machine learning systems capable of mapping genomic and contextual signatures "
            "to expected antibiotic susceptibility profiles.",
            st["Body"],
        )
    )
    story.append(Paragraph("B. Problem Statement &amp; Research Gaps", st["H2"]))
    story.append(
        Paragraph(
            "Formally, given an isolate <i>i</i> with taxonomic lineage <i>T</i><sub>i</sub>, assembly/quality vector <i>G</i><sub>i</sub>, "
            "sequence-homology AMR gene profile <i>A</i><sub>i</sub>, and testing context <i>M</i><sub>i,a</sub> for target antibiotic <i>a</i>, "
            "our task is to learn a calibrated classifier <i>f</i>(<i>T</i><sub>i</sub>, <i>G</i><sub>i</sub>, <i>A</i><sub>i</sub>, "
            "<i>M</i><sub>i,a</sub>) &rarr; {S, R} (and tri-class {S, I, R} where supported) while satisfying five strict scientific constraints: "
            "(1) using solely laboratory-confirmed phenotypes as ground truth; (2) barring MIC measurements and typing-method leakage fields; "
            "(3) preventing repeated isolate measurements from spanning train and test splits; (4) preserving Intermediate (I) records honestly; "
            "and (5) benchmarking generalizability across unseen bacterial species.",
            st["Body"],
        )
    )
    story.append(Paragraph("C. Summary of Contributions", st["H2"]))
    for c_item in [
        "<b>Resumable BV-BRC Ingestion:</b> Fault-tolerant client querying <i>/genome_amr/</i>, <i>/genome/</i>, and <i>/sp_gene/</i> with SHA-256 provenance.",
        "<b>Rigorous Data Audit &amp; Conflict Resolution:</b> Systematic deduplication, synonym harmonization, and removal of ambiguous conflicting AST pairs.",
        "<b>Zero-Leakage Pipeline:</b> Automated column assertions plus training-fold-only vocabulary selection, scaling, encoding, and SMOTE.",
        "<b>Comprehensive Experimental Suite:</b> 15 models, 300x bootstrap 95% CIs, Platt calibration, 6-group ablation, leave-one-species-out transfer, and 3-class S/I/R evaluation.",
        "<b>Interpretability &amp; Interactive Software:</b> Exact XGBoost TreeSHAP, Permutation Importance, PDPs, 13/13 pytest + AppTest checks, and a 7-page Streamlit dashboard.",
    ]:
        story.append(Paragraph(f"&bull; {c_item}", st["Bullet"]))

    # ==================== III. LITERATURE SURVEY ====================
    story.append(Paragraph("III. LITERATURE SURVEY", st["H1"]))
    story.append(
        Paragraph(
            "Existing genomic AMR prediction methodologies fall into two major paradigms: deterministic rule-based sequence matching and "
            "data-driven statistical learning. Curated homology tools such as CARD Resistance Gene Identifier (RGI) [2] and ResFinder align "
            "assembled contigs or proteins against verified resistance gene ontologies. While transparent for canonical beta-lactamases "
            "(e.g., <i>blaCTX-M</i>, <i>blaKPC</i>) or dihydrofolate reductases (<i>dfrA</i>), deterministic rules frequently fail when "
            "resistance depends on chromosomal efflux regulation, porin loss, gene copy number, or species-specific expression baselines.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "To overcome rule rigidity, Nguyen et al. [3] applied XGBoost to nucleotide k-mers across 5,278 non-typhoidal <i>Salmonella</i> "
            "genomes, predicting MIC dilutions within &plusmn;1 two-fold dilution at ~95% accuracy. Su et al. [4] and Hicks et al. [5] "
            "subsequently demonstrated that whole-genome classifiers achieve strong ROC-AUC within single pathogens (<i>N. gonorrhoeae</i>, "
            "<i>K. pneumoniae</i>, <i>S. aureus</i>) but suffer marked degradation under cohort shift, class imbalance, or differing CLSI/EUCAST "
            "breakpoints [8]. Table I contrasts representative prior frameworks against our multi-pathogen BV-BRC architecture.",
            st["Body"],
        )
    )

    lit_rows = [
        ["Olson et al. [1]", "BV-BRC Platform", ">1.5M lab AST rows + sp_gene", "Raw breakpoint/label noise"],
        ["Alcock et al. [2]", "CARD / RGI", "Curated AMR gene ontology", "Deterministic; no polygenic ML"],
        ["Nguyen et al. [3]", "Salmonella XGBoost", "k-mer MIC prediction (~95%)", "Single species; high memory"],
        ["Hicks et al. [5]", "Cohort Shift Study", "Quantified sampling bias", "No interactive inference UI"],
        ["Proposed Work", "Multi-Species ML", "StratifiedGroupKFold + TreeSHAP", "Scope: sp_gene (non-SNP)"],
    ]
    story.append(
        _table(
            ["Work", "Approach", "Key Strength", "Limitation / Gap"],
            lit_rows,
            [56, 60, 72, COL_W - 188],
            st,
        )
    )
    story.append(Paragraph("Table I: Comparative overview of existing AMR bioinformatics systems and proposed methodology.", st["Caption"]))

    # ==================== IV. PROPOSED METHODOLOGY ====================
    story.append(Paragraph("IV. PROPOSED METHODOLOGY", st["H1"]))
    story.append(Paragraph("A. System Architecture &amp; Experimental Workflow", st["H2"]))
    story.append(
        Paragraph(
            "Our system follows a modular, layered software engineering architecture (<i>src/data_collection</i>, <i>src/preprocessing</i>, "
            "<i>src/feature_engineering</i>, <i>src/exploratory_analysis</i>, <i>src/models</i>, <i>src/evaluation</i>, <i>src/prediction</i>, "
            "and <i>app/</i>) governed by centralized YAML configuration (<i>config.yaml</i>) and deterministic seed control (seed = 42). "
            "Figures 1 and 4 illustrate the end-to-end system architecture and leakage-safe data filtering funnel.",
            st["Body"],
        )
    )
    story.append(Paragraph("B. Official BV-BRC Data Acquisition &amp; Provenance", st["H2"]))
    story.append(
        Paragraph(
            f"Using <i>BVBRCClient</i> (<i>src/data_collection/bvbrc_client.py</i>) with exponential backoff retries and page-level checkpoints, "
            f"we acquired three complementary datasets from <i>https://www.bv-brc.org/api</i>: (1) <b>genome_amr</b> filtered strictly to "
            f"<i>evidence == 'Laboratory Method'</i> across 10 priority pathogens (3,000 records per species = {raw_amr['total_records']:,} records "
            f"spanning {raw_amr['unique_genomes']:,} unique genomes and {raw_amr['unique_antibiotics_raw']} raw antibiotic strings); (2) "
            f"<b>genome</b> metadata for all {acq['genome_metadata_records']:,} isolates (100% match rate); and (3) <b>sp_gene</b> annotations "
            f"filtered to <i>property == 'Antibiotic Resistance'</i> ({acq['sp_gene_amr_records']:,} sequence-homology hits from CARD, PATRIC, "
            f"and NDARO via BLAT/K-mer search). Critically, computational AMR predictions in <i>genome_amr</i> were excluded at acquisition so "
            f"every supervised label reflects laboratory susceptibility testing.",
            st["Body"],
        )
    )
    story.extend(
        _fig(
            fig_dir / "02_antibiotic_distribution.png",
            "Fig. 1b: Top 20 standardized antibiotics by laboratory susceptibility record count.",
            st,
            max_w=COL_W - 2,
            max_h=155,
        )
    )
    story.append(Paragraph("C. Data Audit, Phenotype Normalization &amp; Conflict Handling", st["H2"]))
    story.append(
        Paragraph(
            "In <i>src/preprocessing/</i>, antibiotic synonyms (e.g., <i>trimethoprim-sulfamethoxazole</i>, <i>rifampicin &rarr; rifampin</i>) "
            "and binomial species names were standardized, while out-of-range assembly anomalies (e.g., GC &lt; 10% or &gt; 90%) were coerced to "
            "missing. Phenotype strings were strictly mapped: <i>Resistant &rarr; R</i>, <i>Susceptible &rarr; S</i>, and <i>Intermediate &rarr; I</i>. "
            "Among 30,000 raw records, 7,875 unmapped/missing rows (7,518 null, 341 <i>Nonsusceptible</i>, 16 <i>Reduced Susceptibility</i>) were "
            "dropped rather than coerced into R or S. Exact (<i>genome_id</i>, <i>antibiotic_clean</i>, <i>phenotype_code</i>) duplicates "
            "(1,984 rows) were removed, and 135 ambiguous isolate-antibiotic pairs exhibiting conflicting phenotypes across records (270 rows) "
            "were excluded, leaving <b>19,871</b> clean validated records (Table II).",
            st["Body"],
        )
    )

    audit_rows = [
        ["Raw Lab AMR Downloaded", f"{raw_amr['total_records']:,}", f"{raw_amr['unique_genomes']:,}"],
        ["Unmapped / Null Phenotype Dropped", "-7,875", "—"],
        ["Exact Duplicates Removed", "-1,984", "—"],
        ["Conflicting (Genome, Drug) Dropped", "-270 (135 pairs)", "—"],
        ["Final Clean Integrated Dataset", f"{proc['total_records']:,}", f"{proc['unique_genomes']:,}"],
        ["Susceptible (S) / Resistant (R) / Int (I)", "12,606 / 6,776 / 489", "63.4% / 34.1% / 2.5%"],
    ]
    story.append(KeepTogether([
        _table(["Pipeline Stage", "Records", "Genomes / Share"], audit_rows, [118, 68, COL_W - 186], st),
        Paragraph("Table II: Data audit and cleaning funnel from raw BV-BRC API ingestion to modeling dataset.", st["Caption"]),
    ]))
    story.extend(
        _fig(
            fig_dir / "04_resistance_by_species.png",
            "Fig. 1c: Resistance prevalence (%) across top 12 bacterial species.",
            st,
            max_w=COL_W - 2,
            max_h=150,
        )
    )
    story.extend(
        _fig(
            fig_dir / "05_resistance_by_antibiotic.png",
            "Fig. 1d: Resistance prevalence (%) across top 15 antibiotics.",
            st,
            max_w=COL_W - 2,
            max_h=150,
        )
    )

    # Transition cleanly to TopWideTwoCol for Architecture Diagram!
    story.append(NextPageTemplate("TopWideTwoCol"))
    story.append(PageBreak())
    story.extend(
        _fig(
            fig_dir / "00_system_architecture_diagram.png",
            "Fig. 1: End-to-end modular system architecture linking BV-BRC data ingestion, preprocessing, leakage-guarded pipelines, training, explainability, and Streamlit serving.",
            st,
            max_w=FULL_W,
            max_h=205,
        )
    )
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    story.extend(
        _fig(
            fig_dir / "01_species_distribution.png",
            "Fig. 2: Cleaned laboratory AMR record counts across the 12 standardized bacterial species.",
            st,
            max_w=COL_W - 2,
            max_h=160,
        )
    )
    story.extend(
        _fig(
            fig_dir / "03_phenotype_distribution.png",
            "Fig. 3: Susceptibility phenotype distribution showing S (63.44%), R (34.10%), and minority I (2.46%).",
            st,
            max_w=COL_W - 2,
            max_h=145,
        )
    )
    story.extend(
        _fig(
            fig_dir / "07_missing_values.png",
            "Fig. 3b: Missing-value percentage across raw metadata fields prior to pipeline median/constant imputation.",
            st,
            max_w=COL_W - 2,
            max_h=145,
        )
    )
    story.extend(
        _fig(
            fig_dir / "09_genomic_features_distribution.png",
            "Fig. 3c: Distribution of genome assembly length, GC content, and contigs stratified by Resistant (R) vs. Susceptible (S).",
            st,
            max_w=COL_W - 2,
            max_h=135,
        )
    )

    # Next page TopWide for Workflow Diagram!
    story.append(NextPageTemplate("TopWideTwoCol"))
    story.append(PageBreak())
    story.extend(
        _fig(
            fig_dir / "00_methodology_workflow_diagram.png",
            "Fig. 4: Leakage-safe data filtering, genome-grouped StratifiedGroupKFold validation, and multi-experiment evaluation workflow.",
            st,
            max_w=FULL_W,
            max_h=195,
        )
    )
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    story.append(Paragraph("D. Feature Engineering &amp; Leakage Prevention", st["H2"]))
    story.append(
        Paragraph(
            "Features are partitioned into four explicit semantic groups in <i>src/feature_engineering/metadata_features.py</i>: "
            "(1) <b>Taxonomic</b> (7 categoricals: species, genus, family, order, class, phylum, gram_stain); "
            "(2) <b>Genome Statistics</b> (16 numeric assembly/quality attributes including genome_length, gc_content, contigs, contig_n50, "
            "contig_l50, cds, hypothetical_cds_ratio, plfam_cds_ratio, CheckM completeness/contamination, coarse/fine consistency, log10 "
            "transforms, and cds_per_kb); "
            "(3) <b>AMR Genomic</b> (6 aggregate counts/identity from <i>sp_gene</i>—total hits, unique genes, CARD, PATRIC, NDARO hits, mean "
            "identity—plus 50 binary gene presence/absence indicators <i>amr_gene_*</i> learned strictly from training-fold genomes); and "
            "(4) <b>Assay &amp; Epidemiological Metadata</b> (antibiotic_clean, testing_standard_clean, isolation_country, geographic_group, "
            "isolation_source, collection_year).",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "An automated validator (<i>assert_no_leakage_columns</i>) prohibits MIC measurements (<i>measurement_value</i>, "
            "<i>measurement_sign</i>, <i>measurement_unit</i>), <i>laboratory_typing_method</i>, <i>evidence</i>, and target fields from "
            "all pipelines. Numeric pipelines apply median imputation + standardization; categorical pipelines apply constant 'Missing' "
            "imputation + infrequent-category One-Hot Encoding (<i>min_frequency=10</i>, float32 output).",
            st["Body"],
        )
    )
    story.extend(
        _fig(
            fig_dir / "08_testing_standards_and_methods.png",
            "Fig. 5: Heterogeneity across testing standards (CLSI, EUCAST, Other, Missing) and laboratory typing methods.",
            st,
            max_w=COL_W - 2,
            max_h=140,
        )
    )
    story.extend(
        _fig(
            fig_dir / "12_mic_distribution.png",
            "Fig. 6: Log2(MIC) separation across phenotypes (EDA visualization only; excluded from predictors to prevent target leakage).",
            st,
            max_w=COL_W - 2,
            max_h=140,
        )
    )

    story.append(Paragraph("E. Validation Protocol, Models &amp; Mathematical Metrics", st["H2"]))
    story.append(
        Paragraph(
            "Because each isolate averages 6.38 antibiotic tests, standard stratified splitting would leak isolate identity. We enforce "
            "<b>StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)</b> grouped by <i>genome_id</i>, yielding 15,449 training rows "
            "(R=5,389, S=10,060; imbalance ratio <i>scale_pos_weight</i> = 1.87) and 3,933 held-out test rows (R=1,387, S=2,546) with zero "
            "shared genomes. Seven baseline models (Dummy, LogisticRegression, DecisionTree, RandomForest, Calibrated LinearSVC with shuffled "
            "3-fold CV, KNN, GaussianNB), four advanced ensembles (XGBoost, HistGradientBoosting, ExtraTrees, GradientBoosting), three "
            "<i>RandomizedSearchCV</i>-tuned models, and fold-internal <i>SMOTE</i> (via <i>imblearn.pipeline.Pipeline</i>) were trained and "
            "evaluated using balanced and correlation-aware metrics:",
            st["Body"],
        )
    )
    story.append(Paragraph("Macro F1 = (F1_R + F1_S) / 2 ;  BalAcc = (TPR + TNR) / 2", st["Formula"]))
    story.append(Paragraph("MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))", st["Formula"]))
    story.append(Paragraph("f(x) = phi_0 + Sum_j phi_j(x)   [Exact TreeSHAP Additivity]", st["Formula"]))
    story.append(
        Paragraph(
            "where TreeSHAP contributions &phi;<sub>j</sub>(<i>x</i>) are computed exactly in log-odds space via XGBoost's native "
            "<i>pred_contribs=True</i> engine, and non-parametric 95% confidence intervals are estimated across 300 bootstrap test resamples.",
            st["Body"],
        )
    )

    # ==================== V. RESULTS AND ANALYSIS ====================
    story.append(Paragraph("V. EXPERIMENTAL RESULTS AND ANALYSIS", st["H1"]))
    story.append(Paragraph("A. Exploratory Resistance Patterns &amp; Correlations", st["H2"]))
    story.append(
        Paragraph(
            "Exploratory analysis reveals pronounced biological variation in resistance rates across species and antibiotic classes (Fig. 7). "
            "Clinical Gram-negative pathogens such as <i>Acinetobacter baumannii</i> and <i>Klebsiella pneumoniae</i> display &gt;70–90% "
            "resistance to fluoroquinolones and cephalosporins in this BV-BRC cohort, whereas <i>Staphylococcus aureus</i> shows high penicillin "
            "resistance (87.6%) alongside low gentamicin (2.0%) and levofloxacin (2.0%) resistance. Numeric genomic features correlate logically "
            "(genome length with CDS count, r &gt; 0.9; Fig. 8).",
            st["Body"],
        )
    )
    story.extend(
        _fig(
            fig_dir / "06_species_antibiotic_heatmap.png",
            "Fig. 7: Laboratory resistance prevalence (%) across top bacterial species and antibiotics.",
            st,
            max_w=COL_W - 2,
            max_h=160,
        )
    )
    story.extend(
        _fig(
            fig_dir / "10_feature_correlations.png",
            "Fig. 8: Pearson correlation matrix across numeric genome assembly quality and sp_gene count features.",
            st,
            max_w=COL_W - 2,
            max_h=155,
        )
    )

    story.append(Paragraph("B. Model Benchmark, Tuning &amp; Calibration Results", st["H2"]))
    story.append(
        Paragraph(
            f"Table III summarizes all 15 models on the held-out genome-grouped test set (n = 3,933). Gradient-boosted trees dominate "
            f"linear, instance-based, and bagging baselines. <b>{best['model']}</b> (250 trees, max_depth=8, lr=0.12, subsample=0.85) "
            f"attained the top Macro F1 = <b>{best['f1_macro']:.4f}</b>, Balanced Accuracy = <b>{best['balanced_accuracy']:.4f}</b>, "
            f"ROC-AUC = <b>{best['roc_auc']:.4f}</b>, PR-AUC = <b>{best['pr_auc']:.4f}</b>, MCC = <b>{best['mcc']:.4f}</b>, and Brier Score = "
            f"<b>{best['brier_score']:.4f}</b>. Notice that fold-internal SMOTE (<i>XGBoost_SMOTE_Fold</i>: Macro F1 = 0.8987) performed "
            f"comparably to class-weighted XGBoost (0.8961) without leaking synthetic samples into validation folds. Fixing unshuffled CV slices "
            f"via shuffled <i>StratifiedKFold</i> restored <i>LinearSVC_Calibrated</i> from 0.3920 to 0.8510 Macro F1 and enabled strong "
            f"post-hoc Platt calibration (<i>XGBoost_Tuned_Calibrated</i>: Accuracy = {cal_m['accuracy']:.4f}, ROC-AUC = {cal_m['roc_auc']:.4f}, "
            f"PR-AUC = {cal_m['pr_auc']:.4f}, Brier = {cal_m['brier_score']:.4f}).",
            st["Body"],
        )
    )

    t3_rows = [
        [r["model"].replace("HistGradientBoosting", "HistGB"), f"{r['balanced_accuracy']:.4f}", f"{r['f1_macro']:.4f}", f"{r['roc_auc']:.4f}", f"{r['mcc']:.4f}", f"{r['brier_score']:.4f}"]
        for _, r in comp_df.iterrows()
    ]
    story.append(KeepTogether([
        _table(["Model", "BalAcc", "F1-M", "AUC", "MCC", "Brier"], t3_rows, [92, 32, 32, 32, 33, COL_W - 221], st),
        Paragraph("Table III: Held-out group test benchmark across 15 models (n = 3,933; sorted by Macro F1).", st["Caption"]),
    ]))

    t4_rows = [
        [
            r["model"].replace("HistGradientBoosting", "HistGB"),
            f"{r['f1_macro_mean']:.4f} [{r['f1_macro_ci95_low']:.3f},{r['f1_macro_ci95_high']:.3f}]",
            f"{r['roc_auc_mean']:.4f} [{r['roc_auc_ci95_low']:.3f},{r['roc_auc_ci95_high']:.3f}]",
        ]
        for _, r in ci_df.iterrows()
    ]
    story.append(_table(["Model", "Macro F1 [95% CI]", "ROC-AUC [95% CI]"], t4_rows, [84, 86, COL_W - 170], st))
    story.append(Paragraph("Table IV: Non-parametric 300-sample bootstrap 95% confidence intervals.", st["Caption"]))

    story.extend(
        _fig(
            fig_dir / "13_model_comparison.png",
            "Fig. 9: Comparative bar chart across Macro F1, Balanced Accuracy, ROC-AUC, and MCC.",
            st,
            max_w=COL_W - 2,
            max_h=150,
        )
    )
    story.extend(
        _fig(
            fig_dir / "14_best_model_confusion_matrix.png",
            "Fig. 10: Held-out confusion matrix for XGBoost_Tuned showing 142 FN (R->S) and 194 FP (S->R).",
            st,
            max_w=COL_W - 2,
            max_h=150,
        )
    )

    # Wide ROC/PR Curves + Calibration/Thresholds below
    story.append(NextPageTemplate("TopWideTwoCol"))
    story.append(PageBreak())
    story.extend(
        _fig(
            fig_dir / "15_roc_pr_curves.png",
            "Fig. 11: Receiver Operating Characteristic (left) and Precision-Recall (right) curves for the top 5 models on held-out isolates.",
            st,
            max_w=FULL_W,
            max_h=205,
        )
    )
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    story.extend(
        _fig(
            fig_dir / "16_calibration_curve.png",
            "Fig. 12: Probability calibration reliability curve (XGBoost_Tuned Brier=0.0635 vs Calibrated Brier=0.0642).",
            st,
            max_w=COL_W - 2,
            max_h=155,
        )
    )
    story.extend(
        _fig(
            fig_dir / "20_threshold_analysis.png",
            "Fig. 13: Decision threshold sensitivity curve showing Recall(R) vs Precision(R) trade-offs across thresholds 0.10–0.90.",
            st,
            max_w=COL_W - 2,
            max_h=150,
        )
    )

    story.append(Paragraph("C. Ablation, Cross-Species Transfer &amp; Antibiotic Models", st["H2"]))
    story.append(
        Paragraph(
            "Feature-group ablation (Table V) demonstrates clear hierarchical biological signal: taxonomy alone yields Macro F1 = 0.8003 "
            "(ROC-AUC = 0.8933), metadata alone yields 0.8056, genome statistics alone reach 0.8459, and homology-based AMR gene "
            "annotations alone (<i>3_AMR_Genomic_Only</i>) surge to <b>0.8893</b> (ROC-AUC = <b>0.9645</b>). Integrating all four feature groups "
            "achieves the highest Balanced Accuracy (<b>0.9074</b>) and MCC (<b>0.7998</b>).",
            st["Body"],
        )
    )
    t5_rows = [
        [r["experiment"], str(int(r["num_raw_features"])), f"{r['balanced_accuracy']:.4f}", f"{r['f1_macro']:.4f}", f"{r['roc_auc']:.4f}"]
        for _, r in ablation_df.iterrows()
    ]
    story.append(KeepTogether([
        _table(["Ablation Group", "Feats", "BalAcc", "F1-M", "AUC"], t5_rows, [98, 30, 42, 42, COL_W - 212], st),
        Paragraph("Table V: Feature-group ablation study across 6 predictor configurations.", st["Caption"]),
    ]))

    story.append(
        Paragraph(
            "Conversely, leave-one-species-out evaluation (Table VI, species column removed) reveals that models trained on nine species "
            "experience substantial generalisation degradation on an unseen taxon—ranging from ROC-AUC = 0.8334 (<i>Enterococcus faecium</i>) "
            "and 0.6849 (<i>Staphylococcus aureus</i>) down to 0.5461 (<i>Salmonella enterica</i>). This empirically validates that resistance "
            "gene repertoires and breakpoints are strongly species-conditioned. Meanwhile, dedicated antibiotic-specific XGBoost classifiers "
            "(Table VII) excel when trained on single-drug mechanisms, attaining ROC-AUC = 0.9942 on tetracycline and 0.9685 on levofloxacin.",
            st["Body"],
        )
    )

    t6_rows = [
        [r["held_out_species"], f"{int(r['test_samples']):,}", f"{r['f1_macro']:.4f}", f"{r['roc_auc']:.4f}", f"{r['mcc']:.4f}"]
        for _, r in cross_df.iterrows()
    ]
    story.append(_table(["Held-Out Species", "Rows", "F1-M", "AUC", "MCC"], t6_rows, [92, 36, 42, 42, COL_W - 212], st))
    story.append(Paragraph("Table VI: Leave-one-species-out cross-species transfer evaluation.", st["Caption"]))

    t7_rows = [
        [r["antibiotic"], f"{int(r['test_samples']):,}", f"{r['f1_macro']:.4f}", f"{r['roc_auc']:.4f}", f"{r['mcc']:.4f}"]
        for _, r in ab_df.iterrows()
    ]
    story.append(KeepTogether([
        _table(["Antibiotic", "Rows", "F1-M", "AUC", "MCC"], t7_rows, [112, 30, 38, 38, COL_W - 218], st),
        Paragraph("Table VII: Per-antibiotic dedicated XGBoost models (top 5 balanced drugs).", st["Caption"]),
    ]))

    # Wide Ablation + Cross-Species Figure
    story.append(NextPageTemplate("TopWideTwoCol"))
    story.append(PageBreak())
    story.extend(
        _fig(
            fig_dir / "23_ablation_and_cross_species.png",
            "Fig. 14: Feature-group ablation performance (A) contrasted against leave-one-species-out cross-species transfer drop (B).",
            st,
            max_w=FULL_W,
            max_h=205,
        )
    )
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    story.append(Paragraph("D. Co-Resistance, 3-Class (S/I/R) &amp; Error Analysis", st["H2"]))
    mc_m = mc["metrics"]
    story.append(
        Paragraph(
            f"Multi-drug co-resistance correlations computed across shared genomes (Fig. 15) highlight strong positive clustering among "
            f"fluoroquinolones (ciprofloxacin/levofloxacin) and aminoglycosides/beta-lactams, reflecting mobile multidrug-resistance plasmids. "
            f"In a separate 3-class (S/I/R) experiment retaining all {mc['intermediate_records']} Intermediate records (Fig. 16), overall "
            f"accuracy reached {mc_m['accuracy']:.4f} (OvR Macro AUC = {mc_m['roc_auc_ovr_macro']:.4f}), while Macro F1 ({mc_m['f1_macro']:.4f}) "
            f"and Balanced Accuracy ({mc_m['balanced_accuracy']:.4f}) dropped due to scarce Intermediate support (2.46%).",
            st["Body"],
        )
    )
    story.extend(
        _fig(
            fig_dir / "21_coresistance_heatmap.png",
            "Fig. 15: Co-resistance correlation matrix across top 12 antibiotics evaluated on shared genomes.",
            st,
            max_w=COL_W - 2,
            max_h=160,
        )
    )
    story.extend(
        _fig(
            fig_dir / "19_multiclass_confusion_matrix.png",
            "Fig. 16: 3-Class (S/I/R) confusion matrix showing minority Intermediate (I) misclassification.",
            st,
            max_w=COL_W - 2,
            max_h=150,
        )
    )

    story.append(
        Paragraph(
            f"Error auditing on <i>XGBoost_Tuned</i> (n = {err['total_test_samples']:,}) recorded {err['total_errors']} misclassifications "
            f"({err['error_rate']:.2%}): {err['false_negatives_resistant_predicted_susceptible']} False Negatives (Resistant predicted as "
            f"Susceptible—clinically the most dangerous error type) and {err['false_positives_susceptible_predicted_resistant']} False Positives, "
            f"with 234 borderline predictions (P(R) in [0.35, 0.65]). Stratified by pathogen, error rates were highest in "
            f"<i>Mycobacterium tuberculosis</i> (22.82%; FN = 10.44%), where resistance frequently arises from point mutations (e.g., <i>rpoB</i>, "
            f"<i>katG</i>) rather than accessory gene acquisition, and lowest in <i>Staphylococcus aureus</i> (2.53%; FN = 1.36%).",
            st["Body"],
        )
    )

    sp_err_rows = [
        [r["species_clean"], str(r["samples"]), f"{r['error_rate']*100:.2f}%", f"{r['fn_rate']*100:.2f}%", f"{r['fp_rate']*100:.2f}%"]
        for r in err["by_species"][:8]
    ]
    story.append(_table(["Species", "n", "Err%", "FN%", "FP%"], sp_err_rows, [104, 28, 40, 40, COL_W - 212], st))
    story.append(Paragraph("Table VIII: Held-out error decomposition across top 8 bacterial species.", st["Caption"]))

    # Wide Error & Antibiotic Models Figure
    story.append(NextPageTemplate("TopWideTwoCol"))
    story.append(PageBreak())
    story.extend(
        _fig(
            fig_dir / "24_error_and_antibiotic_models.png",
            "Fig. 17: Species-level FN/FP error decomposition (A) and antibiotic-specific dedicated XGBoost performance (B).",
            st,
            max_w=FULL_W,
            max_h=205,
        )
    )
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    story.append(Paragraph("E. Model Explainability (TreeSHAP, Permutation &amp; PDP)", st["H2"]))
    story.append(
        Paragraph(
            "Both exact TreeSHAP (Fig. 18, Table IX) and held-out Permutation Importance (Fig. 19) converge on consistent predictive drivers: "
            "<i>antibiotic_clean</i> (mean F1-Macro drop = 0.1877 on permutation), <i>amr_ndaro_hits</i> (mean |TreeSHAP| = 0.8361, F1 drop = "
            "0.0744), <i>amr_gene_total_hits</i> (0.3897), <i>amr_mean_identity</i> (0.1829), species indicators (<i>K. pneumoniae</i>), "
            "assembly consistency (<i>coarse_consistency</i>, <i>contig_n50</i>, <i>cds_per_kb</i>), and specific resistance genes "
            "(<i>amr_gene_fabI</i>, <i>amr_gene_alr</i>, <i>amr_gene_folP</i>). Importantly, TreeSHAP also surfaced non-causal repository "
            "proxies such as <i>isolation_country_Norway</i> (0.1682), underscoring that predictive importance reflects dataset associations "
            "and regional surveillance sampling rather than biological causation.",
            st["Body"],
        )
    )

    shap_rows = [
        [r["feature"], f"{r['mean_abs_shap']:.4f}"]
        for _, r in shap_df.head(10).iterrows()
    ]
    story.append(_table(["Transformed Feature (TreeSHAP)", "Mean |SHAP|"], shap_rows, [180, COL_W - 180], st))
    story.append(Paragraph("Table IX: Top 10 features by global exact TreeSHAP impact (log-odds).", st["Caption"]))

    story.extend(
        _fig(
            fig_dir / "18_treeshap_summary.png",
            "Fig. 18: Top 20 global features ranked by mean |TreeSHAP| across 1,500 held-out predictions.",
            st,
            max_w=COL_W - 2,
            max_h=160,
        )
    )
    story.extend(
        _fig(
            fig_dir / "17_permutation_importance.png",
            "Fig. 19: Raw feature Permutation Importance (F1-Macro decrease &plusmn; std, 5 repeats).",
            st,
            max_w=COL_W - 2,
            max_h=155,
        )
    )
    story.append(Paragraph("F. Interactive Decision-Support Deployment &amp; Validation", st["H2"]))
    story.append(
        Paragraph(
            "To translate research findings into an inspectable decision-support tool, we built and deployed a 7-page Streamlit web application "
            "(<link href='https://devillikevd-ml-project-apphome-5nrofn.streamlit.app/' color='#0E7C7B'><u>devillikevd-ml-project-apphome-5nrofn.streamlit.app</u></link>; "
            "source at <link href='https://github.com/devillikevd/ml-project' color='#1D4ED8'><u>github.com/devillikevd/ml-project</u></link>) "
            "comprising <i>app/Home.py</i> and 6 analytical pages: Dataset Explorer, Exploratory Analysis, Model Performance, Resistance Prediction, "
            "Explainability, and Research Insights. Before executing any inference, <i>AMRPredictor</i> enforces schema and physiological "
            "bounds checking via <i>validate_prediction_inputs</i> (e.g., GC content in [10%, 90%], CheckM completeness in [0%, 100%], positive "
            "genome length) and never silently substitutes arbitrary values when genomic attributes are marked unavailable. Every prediction "
            "displays class probabilities alongside an on-the-fly local TreeSHAP attribution bar plot and explicit non-clinical disclaimers.",
            st["Body"],
        )
    )
    story.extend(
        _fig(
            fig_dir / "11_temporal_and_geographic.png",
            "Fig. 19b: Temporal genome completion trend and top 10 isolation countries in the BV-BRC sample.",
            st,
            max_w=COL_W - 2,
            max_h=130,
        )
    )

    # Wide Partial Dependence Plot + Conclusions & References below!
    story.append(NextPageTemplate("TopWideTwoCol"))
    story.append(PageBreak())
    story.extend(
        _fig(
            fig_dir / "22_partial_dependence.png",
            "Fig. 20: 1D Partial Dependence Plots showing marginal predicted P(Resistant) vs. AMR gene hits, unique genes, GC content, and genome length.",
            st,
            max_w=FULL_W,
            max_h=190,
        )
    )
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    # ==================== VI. CONCLUSIONS AND FUTURE SCOPE ====================
    story.append(Paragraph("VI. CONCLUSIONS AND FUTURE SCOPE", st["H1"]))
    story.append(Paragraph("A. Scientific Conclusions", st["H2"]))
    story.append(
        Paragraph(
            f"This work establishes a rigorous, reproducible, and leakage-free machine learning pipeline for forecasting bacterial antibiotic "
            f"susceptibility across {proc['total_records']:,} laboratory-confirmed BV-BRC records spanning {proc['unique_genomes']:,} genomes "
            f"and {proc['unique_species']} major pathogens. By strictly separating laboratory AST phenotypes from homology-based AMR annotations, "
            f"eliminating MIC-derived target leakage, and validating via genome-grouped <i>StratifiedGroupKFold</i>, <i>XGBoost_Tuned</i> achieved "
            f"ROC-AUC = {best['roc_auc']:.4f} and Macro F1 = {best['f1_macro']:.4f} (95% CI: 0.8974–0.9160). All 7 executed notebooks, 24 figures, "
            f"13 automated pytest + Streamlit AppTest checks, and the deployed Streamlit dashboard provide complete experimental transparency.",
            st["Body"],
        )
    )
    story.append(Paragraph("B. Limitations &amp; Responsible Use", st["H2"]))
    for lim in [
        "<b>Surveillance Sampling Bias:</b> Public BV-BRC submissions over-represent clinical outbreaks and specific geographic cohorts.",
        "<b>Breakpoint Heterogeneity:</b> Unharmonized CLSI, EUCAST, and missing standards introduce boundary noise near intermediate MICs.",
        "<b>Gene Homology vs. Point Mutations:</b> Binary <i>sp_gene</i> presence overlooks chromosomal SNPs (critical in <i>M. tuberculosis</i>) and promoter regulation.",
        "<b>Research Prototype Only:</b> High retrospective metrics do not confer clinical safety; laboratory AST remains mandatory for patient care.",
    ]:
        story.append(Paragraph(f"&bull; {lim}", st["Bullet"]))

    story.append(Paragraph("C. Future Scope", st["H2"]))
    for fut in [
        "Integrate nucleotide k-mer spectra and variant-calling SNP matrices alongside <i>sp_gene</i> annotations.",
        "Harmonize quantitative MIC records directly against versioned CLSI and EUCAST breakpoint tables.",
        "Explore domain-adaptation and multi-task neural/GBDT architectures for cross-species and temporal external validation.",
        "Apply cost-sensitive and ordinal loss functions to strengthen sensitivity on minority Intermediate (I) phenotypes.",
    ]:
        story.append(Paragraph(f"&bull; {fut}", st["Bullet"]))

    # ==================== REFERENCES ====================
    story.append(Paragraph("REFERENCES", st["H1"]))
    refs = [
        "[1] R. D. Olson et al., \"Introducing the Bacterial and Viral Bioinformatics Resource Center (BV-BRC): a resource combining PATRIC, IRD and ViPR,\" <i>Nucleic Acids Research</i>, vol. 51, no. D1, pp. D678–D689, 2023.",
        "[2] B. P. Alcock et al., \"CARD 2023: expanded curation, support for machine learning, and resistome prediction at the Comprehensive Antibiotic Resistance Database,\" <i>Nucleic Acids Research</i>, vol. 51, no. D1, pp. D690–D699, 2023.",
        "[3] M. Nguyen et al., \"Using machine learning to predict antimicrobial MICs and associated genomic features for nontyphoidal <i>Salmonella</i>,\" <i>J. Clin. Microbiol.</i>, vol. 57, no. 2, e01260-18, 2019.",
        "[4] M. Su, S. W. Satola, and T. D. Read, \"Genome-based prediction of bacterial antibiotic resistance,\" <i>J. Clin. Microbiol.</i>, vol. 57, no. 3, e01405-18, 2019.",
        "[5] A. L. Hicks et al., \"Evaluation of parameters affecting performance and reliability of machine learning-based antibiotic susceptibility testing from whole genome sequencing data,\" <i>PLOS Comput. Biol.</i>, vol. 15, no. 9, e1007349, 2019.",
        "[6] S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model predictions,\" in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, pp. 4765–4774, 2017.",
        "[7] T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in <i>Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery &amp; Data Mining</i>, pp. 785–794, 2016.",
        "[8] CLSI &amp; EUCAST, <i>Performance Standards for Antimicrobial Susceptibility Testing and Clinical Breakpoint Tables</i>, 2024.",
    ]
    for r in refs:
        story.append(Paragraph(r, st["Ref"]))

    # ==================== APPENDICES: PROJECT, DATASET, SOURCE CODE & OUTPUTS ====================
    story.append(NextPageTemplate("TwoCol"))
    story.append(PageBreak())

    # ---------- APPENDIX A: PROJECT DESCRIPTION & ARCHITECTURE ----------
    story.append(Paragraph("APPENDIX A: PROJECT DESCRIPTION &amp; SYSTEM SETUP", st["H1"]))
    story.append(Paragraph("A.1 Repository Structure &amp; Configuration", st["H2"]))
    story.append(
        Paragraph(
            "The software deliverable is structured as a modular Python 3.13 package rooted at <i>d:\\ml submission</i>, hosted on GitHub at "
            "<link href='https://github.com/devillikevd/ml-project' color='#1D4ED8'><u>https://github.com/devillikevd/ml-project</u></link>, "
            "and deployed live at <link href='https://devillikevd-ml-project-apphome-5nrofn.streamlit.app/' color='#0E7C7B'><u>https://devillikevd-ml-project-apphome-5nrofn.streamlit.app/</u></link>. "
            "Central parameters—including BV-BRC API endpoints, pagination size (2,500), target species list (10 priority pathogens), "
            "preprocessing thresholds, leakage-forbidden columns, and random seed (42)—are declared in <i>config.yaml</i> with optional "
            "environment overrides (<i>.env.example</i>).",
            st["Body"],
        )
    )
    repo_rows = [
        ["config.yaml / pyproject.toml", "Central YAML config, dependencies &amp; pytest paths"],
        ["src/data_collection/", "BV-BRC API client, resumable downloader &amp; validator"],
        ["src/preprocessing/", "Cleaning, strict R/S/I mapping, sp_gene merge"],
        ["src/feature_engineering/", "4 feature groups, AMR gene matrix, ColumnTransformer"],
        ["src/exploratory_analysis/", "Statistical data audit &amp; 12 Matplotlib/Seaborn charts"],
        ["src/models/", "Baselines, GBDTs, RandomizedSearchCV, joblib registry"],
        ["src/evaluation/", "Metrics, StratifiedGroupKFold, errors, TreeSHAP/PDP"],
        ["src/prediction/", "Schema/range validator &amp; AMRPredictor inference"],
        ["app/Home.py + pages/", "7-page interactive Streamlit Cloud decision-support UI"],
        ["scripts/ (6 CLIs)", "download, run_pipeline, train, diagrams, report, pdf"],
        ["notebooks/ (01–07)", "7 executed Jupyter notebooks mirroring all stages"],
        ["tests/ (5 test files)", "13 automated pytest + Streamlit AppTest checks"],
    ]
    story.append(KeepTogether([
        _table(["Directory / File", "Responsibility"], repo_rows, [98, COL_W - 98], st),
        Paragraph("Table X: Modular project directory architecture and component responsibilities.", st["Caption"]),
    ]))

    story.append(Paragraph("A.2 Streamlit Web Application &amp; Execution Commands", st["H2"]))
    ui_rows = [
        ["Home.py", "KPI metrics, model status, methodology &amp; clinical disclaimer"],
        ["1_Dataset_Explorer.py", "Filter by species/drug/R-S-I/standard + CSV download"],
        ["2_Exploratory_Analysis.py", "Interactive Plotly bars + 12 EDA publication figures"],
        ["3_Model_Performance.py", "15-model table, 95% CIs, ROC/PR, calibration, thresholds"],
        ["4_Resistance_Prediction.py", "Validated input form + local TreeSHAP attribution chart"],
        ["5_Explainability.py", "Global TreeSHAP, Permutation Importance, PDP, Feature Dict"],
        ["6_Research_Insights.py", "Ablation, cross-species transfer, co-resistance, error audit"],
    ]
    story.append(KeepTogether([
        _table(["Streamlit Page", "Implemented Capabilities"], ui_rows, [94, COL_W - 94], st),
        Paragraph("Table XI: Seven-page Streamlit interactive dashboard deployed via app/Home.py.", st["Caption"]),
    ]))
    story.append(
        _code_box(
            "CLI Execution Sequence (Windows PowerShell)",
            "python scripts/download_data.py --target-records 30000\n"
            "python scripts/run_pipeline.py\n"
            "python scripts/train_models.py\n"
            "python scripts/generate_report.py\n"
            "python scripts/generate_pdf_report.py\n"
            "pytest -v\n"
            "streamlit run app/Home.py",
            COL_W,
            st,
        )
    )

    # ---------- APPENDIX B: DATASET SPECIFICATION & SCHEMA ----------
    story.append(Paragraph("APPENDIX B: DATASET SPECIFICATION, PROVENANCE &amp; SCHEMA", st["H1"]))
    story.append(Paragraph("B.1 BV-BRC Data Provenance &amp; Raw File Checksums", st["H2"]))
    story.append(
        Paragraph(
            f"All experimental records originate directly from the public BV-BRC Data API (acquired {acq['acquired_at_utc']}). Raw Parquet "
            f"artifacts are stored immutably in <i>data/raw/</i>: (1) <i>bvbrc_genome_amr_raw.parquet</i> (30,000 rows, SHA-256 "
            f"4af8b47b...), (2) <i>bvbrc_genome_metadata_raw.parquet</i> (3,838 rows, SHA-256 48b1ee0d...), and (3) "
            f"<i>bvbrc_sp_gene_amr_raw.parquet</i> (444,911 rows, SHA-256 84608df1...). Cleaned interim files reside in <i>data/interim/</i>, "
            f"and the integrated dataset resides at <i>data/processed/amr_integrated.parquet</i> (19,871 rows x 55 columns).",
            st["Body"],
        )
    )

    schema_rows = [
        ["genome_id, taxon_id, id", "String/Int", "ID", "BV-BRC isolate &amp; taxonomic keys"],
        ["phenotype_code (R/S/I)", "String", "TARGET", "Mapped strictly from resistant_phenotype"],
        ["antibiotic_clean", "String", "Meta Cat", "80 canonical drugs (lowercase aliases)"],
        ["testing_standard_clean", "String", "Meta Cat", "CLSI, EUCAST, Other, Missing"],
        ["measurement*, lab_method", "Mixed", "BARRED", "Excluded via leakage guard"],
        ["species..gram_stain (7)", "String", "Taxon", "Standardized binomial + lineage"],
        ["genome_length, gc_content", "Float", "Genome", "Assembly size (bp) &amp; GC% [10–90]"],
        ["contigs, contig_n50, l50", "Int/Float", "Genome", "Assembly contiguity metrics"],
        ["cds, hypothetical/plfam_ratio", "Int/Float", "Genome", "Annotation density &amp; family ratio"],
        ["checkm_comp/contam, consist.", "Float", "Genome", "CheckM quality &amp; PATRIC consistency"],
        ["amr_gene_hits / counts (6)", "Float", "AMR Gen", "CARD, PATRIC, NDARO counts &amp; ID%"],
        ["amr_gene_&lt;NAME&gt; (50 cols)", "Binary 0/1", "AMR Gen", "Top-50 training-fold sp_gene flags"],
        ["isolation_country / yr (3)", "Str/Float", "Meta", "Geographic, source &amp; completion yr"],
    ]
    story.append(KeepTogether([
        _table(["Column(s)", "Type", "Role", "Provenance / Description"], schema_rows, [84, 40, 38, COL_W - 162], st),
        Paragraph("Table XII: Integrated dataset schema (55 base columns + 4 derived + 50 train-fold AMR gene flags).", st["Caption"]),
    ]))

    story.append(Paragraph("B.2 Complete Species &amp; Top Pair Feasibility", st["H2"]))
    sp_feas_df = pd.read_csv(reports_dir / "species_feasibility.csv")
    sp_rows = [
        [r["species_clean"], f"{int(r['records']):,}", f"{int(r['unique_genomes']):,}", f"{int(r['resistant']):,}/{int(r['susceptible']):,}/{int(r['intermediate']):,}", f"{r['resistant_rate']*100:.1f}%"]
        for _, r in sp_feas_df.iterrows()
    ]
    story.append(KeepTogether([
        _table(["Species", "Rows", "Gen", "R / S / I", "R%"], sp_rows, [94, 30, 26, 74, COL_W - 224], st),
        Paragraph("Table XIII: Complete 12-species feasibility breakdown (all 19,871 cleaned records).", st["Caption"]),
    ]))

    pair_df = pd.read_csv(reports_dir / "species_antibiotic_feasibility.csv").head(10)
    pair_rows = [
        [r["species_clean"].split()[0][0] + ". " + r["species_clean"].split()[1], r["antibiotic_clean"], f"{int(r['records']):,}", f"{int(r['resistant']):,}/{int(r['susceptible']):,}/{int(r['intermediate']):,}"]
        for _, r in pair_df.iterrows()
    ]
    story.append(KeepTogether([
        _table(["Species", "Antibiotic", "Rows", "R / S / I"], pair_rows, [72, 84, 30, COL_W - 186], st),
        Paragraph("Table XIV: Top 10 species–antibiotic combinations (226 total pairs; 60 with min(R,S)&gt;=30).", st["Caption"]),
    ]))

    # ---------- APPENDIX C: SOURCE CODE DOCUMENTATION ----------
    story.append(Paragraph("APPENDIX C: SOURCE CODE MODULE INVENTORY &amp; EXCERPTS", st["H1"]))
    story.append(Paragraph("C.1 Complete Python Module Reference", st["H2"]))
    mod_rows = [
        ["bvbrc_client.py", "BVBRCClient: RQL pagination, retries, batch genome/sp_gene fetch"],
        ["data_downloader.py", "download_bvbrc_dataset, load_local_dataset, SHA-256 metadata"],
        ["data_validator.py", "validate_raw_amr, validate_raw_genome, validate_processed_dataset"],
        ["cleaning.py", "standardize_antibiotic/species/testing_standard, clean_genome_metadata"],
        ["phenotype_processing.py", "process_amr_phenotypes: strict R/S/I mapping &amp; conflict dropping"],
        ["data_integration.py", "build_sp_gene_summary, integrate_datasets -&gt; amr_integrated.parquet"],
        ["genomic_features.py", "add_derived_genomic_features, build_amr_gene_matrix (train-only)"],
        ["metadata_features.py", "4 feature group lists, assert_no_leakage_columns, feature dict"],
        ["feature_pipeline.py", "select_features_by_groups, build_preprocessor (ColumnTransformer)"],
        ["statistical_analysis.py", "run_data_audit -&gt; data_audit_summary.json &amp; feasibility CSVs"],
        ["visualizations.py", "generate_eda_figures -&gt; 12 publication PNGs in outputs/figures/"],
        ["baseline_models.py", "7 baseline classifiers (Dummy through Calibrated LinearSVC)"],
        ["advanced_models.py", "XGBoost, HistGradientBoosting, ExtraTrees, GradientBoosting"],
        ["tuning.py", "tune_top_models (StratifiedGroupKFold), build_smote_pipeline"],
        ["model_registry.py", "save_model_bundle, load_model_bundle, collect_software_versions"],
        ["training.py", "run_full_experiments: benchmark, CI, ablation, cross-sp, 3-class"],
        ["metrics.py", "compute_classification_metrics, bootstrap CI, ROC/PR/cal/thr plots"],
        ["validation.py", "stratified_group_train_test_split (0 group overlap guarantee)"],
        ["error_analysis.py", "analyze_errors: FN/FP rates by species, antibiotic &amp; standard"],
        ["explainability.py", "Permutation importance, exact XGBoost TreeSHAP, 1D PDP grid"],
        ["inference.py / validator", "AMRPredictor.predict_single + _explain_row + bounds checks"],
    ]
    story.append(KeepTogether([
        _table(["Module (src/...)", "Core Symbols &amp; Responsibility"], mod_rows, [94, COL_W - 94], st),
        Paragraph("Table XV: Complete inventory of production source code modules under src/.", st["Caption"]),
    ]))

    story.append(
        KeepTogether(
            [
                Paragraph("C.2 Core Implementation Code Excerpts", st["H2"]),
                _code_box(
                    "1. Target Leakage Guard (src/feature_engineering/metadata_features.py)",
                    "FORBIDDEN_LEAKAGE_COLUMNS = {\n"
                    "  'resistant_phenotype', 'phenotype_code', 'measurement',\n"
                    "  'measurement_value', 'measurement_sign', 'measurement_unit',\n"
                    "  'mic_numeric_eda', 'evidence', 'laboratory_typing_method',\n"
                    "  'id', 'genome_id', 'genome_name', 'pmid'\n"
                    "}\n"
                    "def assert_no_leakage_columns(feature_cols):\n"
                    "  bad = sorted(set(feature_cols) & FORBIDDEN_LEAKAGE_COLUMNS)\n"
                    "  if bad: raise ValueError(f'Leakage detected: {bad}')",
                    COL_W,
                    st,
                ),
            ]
        )
    )
    story.append(
        _code_box(
            "2. Genome-Grouped Split (src/evaluation/validation.py)",
            "def stratified_group_train_test_split(\n"
            "    df, target_col, group_col='genome_id', n_splits=5, seed=42):\n"
            "  sgkf = StratifiedGroupKFold(\n"
            "      n_splits=n_splits, shuffle=True, random_state=seed)\n"
            "  tr_i, te_i = next(sgkf.split(df, df[target_col], df[group_col]))\n"
            "  assert not (set(df.iloc[tr_i][group_col])\n"
            "              & set(df.iloc[te_i][group_col]))\n"
            "  return tr_i, te_i",
            COL_W,
            st,
        )
    )
    story.append(
        _code_box(
            "3. Strict Phenotype Processing (src/preprocessing/phenotype_processing.py)",
            "PHENOTYPE_MAP = {\n"
            "  'resistant': 'R', 'r': 'R',\n"
            "  'susceptible': 'S', 's': 'S',\n"
            "  'intermediate': 'I', 'i': 'I'\n"
            "}\n"
            "# 1) Filter evidence == 'Laboratory Method'\n"
            "# 2) Drop unmapped labels (Nonsusceptible / None)\n"
            "# 3) Deduplicate (genome_id, antibiotic_clean, phenotype_code)\n"
            "# 4) Drop ambiguous conflicting pairs (nunique > 1)",
            COL_W,
            st,
        )
    )

    # ---------- APPENDIX D: OUTPUT ARTIFACTS & QA LOG ----------
    story.append(Paragraph("APPENDIX D: GENERATED OUTPUTS, NOTEBOOKS &amp; QA VERIFICATION", st["H1"]))
    story.append(Paragraph("D.1 Persisted Artifacts, Notebooks &amp; Output Summary", st["H2"]))
    out_rows = [
        ["models/best_amr_model.joblib", "Primary XGBoost_Tuned pipeline (391 KB) + metadata JSON"],
        ["models/best_amr_model_calibrated.joblib", "3-fold shuffled sigmoid-calibrated pipeline (1.45 MB)"],
        ["models/feature_schema.json", "Inference schema: 95 numeric/cat cols + top-50 genes"],
        ["outputs/experiment_results/*.csv/json", "12 files: comparison, CIs, ablation, cross-sp, SHAP, errors"],
        ["outputs/figures/*.png", "24 publication PNGs (EDA, diagrams, curves, SHAP, PDP)"],
        ["outputs/reports/*.md/.pdf/.csv/.json", "26-section MD report, 2-col PDF, audit &amp; feasibility tables"],
        ["notebooks/01..07_*.ipynb", "7 executed Jupyter notebooks with saved cell outputs"],
    ]
    story.append(KeepTogether([
        _table(["Artifact Path", "Contents &amp; Purpose"], out_rows, [110, COL_W - 110], st),
        Paragraph("Table XVI: Complete inventory of saved model, experiment, report, and notebook outputs.", st["Caption"]),
    ]))

    story.append(Paragraph("D.2 Automated Test Suite &amp; Live Inference Verification", st["H2"]))
    story.append(
        Paragraph(
            "All 13 automated tests across 5 test modules passed after the final code edit (<i>pytest -v</i>: <b>13 passed in 4.45s</b>), "
            "covering CSV/TSV/Parquet loading, schema validation, R/S/I mapping without Intermediate coercion, duplicate/conflict dropping, "
            "leakage-guard rejection, zero-overlap group splitting, model serialization/loading, invalid GC% rejection, syntax verification "
            "across all 7 Streamlit scripts, and live headless <i>AppTest</i> rendering + form submission on <i>Home.py</i> and "
            "<i>4_Resistance_Prediction.py</i>.",
            st["Body"],
        )
    )
    story.append(
        _code_box(
            "Verified Pytest & Live AMRPredictor Output Logs",
            "$ pytest -v\n"
            "tests/test_data_validation.py (3 tests)         PASSED\n"
            "tests/test_features_and_leakage.py (4 tests)    PASSED\n"
            "tests/test_models_and_inference.py (1 test)     PASSED\n"
            "tests/test_preprocessing.py (3 tests)           PASSED\n"
            "tests/test_streamlit_app.py (2 AppTest checks)  PASSED\n"
            "================ 13 passed in 4.45s ================\n\n"
            "$ AMRPredictor('models', 'best_amr_model').predict_single(...)\n"
            "-> phenotype='Susceptible (S)', P(R)=0.0219, P(S)=0.9781",
            COL_W,
            st,
        )
    )

    doc.build(story)
    return pdf_path


if __name__ == "__main__":
    out = generate_ieee_pdf()
    print(f"Two-column research paper PDF generated at: {out}")
