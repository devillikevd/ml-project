# Forecast Antibiotic Resistance Patterns in Bacterial Strains to Guide Treatment Protocols

An end-to-end, research-oriented Data Science and Machine Learning system for predicting bacterial antibiotic susceptibility phenotypes (**Resistant [R]**, **Susceptible [S]**, **Intermediate [I]**) using real laboratory-confirmed records from **BV-BRC / PATRIC**.

- **GitHub Repository:** https://github.com/devillikevd/ml-project
- **Live Streamlit App:** https://devillikevd-ml-project-apphome-5nrofn.streamlit.app/
- **Academic Research Paper & Technical Report PDF:** `outputs/reports/Project_Report_AMR_Prediction.pdf`

> **Disclaimer:** This is an academic and research-oriented decision-support prototype, **NOT** a clinically validated diagnostic system or a substitute for professional medical judgment. Predicted phenotypes must never be treated as confirmed laboratory results or used to prescribe antibiotics.

---

## Architecture & ML Workflow

```mermaid
flowchart LR
    A[BV-BRC Data API<br/>genome_amr + genome + sp_gene] --> B[Data Validation & Raw Storage<br/>data/raw/*.parquet]
    B --> C[Cleaning & Phenotype Processing<br/>Lab-only, R/S/I, Conflict Audit]
    C --> D[Data Audit & EDA<br/>outputs/figures & reports]
    D --> E[StratifiedGroupKFold Split<br/>Grouped by genome_id]
    E --> F[Leakage-Safe Feature Pipeline<br/>Taxonomy + Genome Stats + AMR Genes + Metadata]
    F --> G[Baseline & Advanced ML<br/>Tuning, Calibration, SMOTE-in-fold]
    G --> H[Evaluation & Explainability<br/>Metrics, Error Analysis, TreeSHAP, Ablation]
    H --> I[Streamlit Decision-Support App<br/>& Academic Report]
```

## Project Structure

```text
├── app/                         # Streamlit interactive dashboard (Home + 6 pages)
├── configs/                     # Additional experiment configs
├── data/
│   ├── raw/                     # Immutable raw BV-BRC downloads + acquisition_metadata.json
│   ├── interim/                 # Cleaned AMR, genome, and sp_gene summaries
│   ├── processed/               # Integrated modeling dataset + dataset_metadata.json
│   └── external/                # Optional local CSV/TSV/Parquet inputs
├── models/                      # Versioned joblib model bundles & feature_schema.json
├── notebooks/                   # 7 structured Jupyter notebooks (01 to 07)
├── outputs/
│   ├── figures/                 # EDA, evaluation, calibration, and TreeSHAP plots
│   ├── reports/                 # Data audit JSON/CSV & academic_research_report.md
│   └── experiment_results/      # Model comparison, ablation, cross-species, error analysis
├── scripts/                     # CLI entrypoints (download, pipeline, train, report)
├── src/
│   ├── data_collection/         # BV-BRC API client, resumable downloader, validator
│   ├── preprocessing/           # Cleaning, phenotype normalization, integration
│   ├── feature_engineering/     # Genomic/AMR gene matrices, metadata, ColumnTransformer
│   ├── exploratory_analysis/    # Statistical audit & Matplotlib/Seaborn plots
│   ├── models/                  # Baselines, advanced GBDTs, RandomizedSearchCV, registry
│   ├── evaluation/              # Metrics, StratifiedGroupKFold, error analysis, TreeSHAP
│   ├── prediction/              # Input validation & AMRPredictor inference wrapper
│   └── utils/                   # Config, logging, reproducibility helpers
├── tests/                       # Pytest automated test suite
├── config.yaml                  # Central configuration
├── pyproject.toml               # Project metadata & pytest config
└── requirements.txt             # Python dependencies
```

## Scientific & Leakage-Prevention Guarantees

1. **Laboratory-Confirmed Targets Only:** Primary supervised models filter strictly to `evidence == "Laboratory Method"`.
2. **Phenotype Integrity:** Maps `Resistant -> R`, `Susceptible -> S`, `Intermediate -> I` without coercing `Intermediate` or `Nonsusceptible` into `R` or `S`.
3. **Zero Target Leakage:** `measurement_value` (MIC), `measurement_sign`, `laboratory_typing_method`, and `resistant_phenotype` are strictly barred from input features (enforced by `assert_no_leakage_columns`).
4. **Group-Aware Splitting:** Uses `StratifiedGroupKFold` grouped by `genome_id` so multiple antibiotic records from the same isolate never appear in both train and test sets.
5. **In-Fold Preprocessing & Resampling:** `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, AMR gene vocabulary selection, and `SMOTE` are fitted exclusively on training folds.

## Setup & Execution (Windows PowerShell)

```powershell
# 1. Install dependencies (optional if already present)
pip install -r requirements.txt

# 2. Download real BV-BRC data (resumable)
python scripts/download_data.py --target-records 30000

# 3. Run preprocessing, data audit, and EDA figures
python scripts/run_pipeline.py

# 4. Train, tune, evaluate, and explain all models
python scripts/train_models.py

# 5. Generate academic research report from actual outputs
python scripts/generate_report.py

# 6. Run automated tests
pytest -v

# 7. Launch Streamlit application
streamlit run app/Home.py
```

## References

1. Olson, R. D., et al. (2023). *Introducing the Bacterial and Viral Bioinformatics Resource Center (BV-BRC): a resource combining PATRIC, IRD and ViPR.* Nucleic Acids Research.
2. Alcock, B. P., et al. (2023). *CARD 2023: expanded curation, support for machine learning, and resistome prediction at the Comprehensive Antibiotic Resistance Database.* Nucleic Acids Research.
3. CLSI & EUCAST Breakpoint Standards for Antimicrobial Susceptibility Testing.

