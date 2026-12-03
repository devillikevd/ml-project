# Forecast Antibiotic Resistance Patterns in Bacterial Strains to Guide Treatment Protocols

**Generated UTC:** 2026-12-03T17:39:36Z
**GitHub Repository:** https://github.com/devillikevd/ml-project
**Live Streamlit App:** https://devillikevd-ml-project-apphome-5nrofn.streamlit.app/

> **Disclaimer:** This is an academic and research-oriented decision-support prototype, **NOT** a clinically validated diagnostic system or a substitute for professional medical judgment.

## 1. Abstract
Antimicrobial resistance (AMR) poses a critical threat to global public health, creating an urgent need for data-driven susceptibility decision support. This research designs, implements, and rigorously evaluates an end-to-end, leakage-safe machine learning system built on real laboratory-confirmed bacterial isolate records from BV-BRC (PATRIC). From 30,000 raw `Laboratory Method` AMR records spanning 3,838 genomes and 444,911 `sp_gene` AMR annotations, preprocessing and conflict resolution yielded 19,871 validated observations across 3,114 unique genomes, 12 bacterial species, and 80 antibiotics. Evaluated on a strict genome-grouped `StratifiedGroupKFold` test split (`n = 3,933`), `XGBoost_Tuned` achieved Macro F1 = 0.9072, Balanced Accuracy = 0.9107, ROC-AUC = 0.9702, PR-AUC = 0.9446, and MCC = 0.8148.

## 2. Introduction
Conventional phenotypic antimicrobial susceptibility testing (AST) requires 24–72 hours of bacterial culture, delaying targeted therapy. Whole-genome sequencing paired with curated AMR repositories such as BV-BRC/PATRIC enables predictive modeling of susceptibility phenotypes (Resistant `R`, Susceptible `S`, Intermediate `I`) prior to or alongside phenotypic confirmation.

## 3. Problem Statement
Given taxonomic lineage, genome assembly statistics, sequence-annotated AMR gene presence/absence (`sp_gene`), and standardized testing metadata, predict whether a bacterial isolate exhibits a Resistant (`R`), Susceptible (`S`), or Intermediate (`I`) laboratory phenotype against a target antibiotic without introducing isolate-level or MIC-derived target leakage.

## 4. Research Motivation
Many published AMR machine learning prototypes leak isolate identifiers across train/test splits, mix computational resistance predictions with laboratory AST targets, or coerce `Intermediate` phenotypes arbitrarily. This project addresses those pitfalls through strict evidence filtering, conflict auditing, group-aware cross-validation, and multi-angle robustness testing.

## 5. Objectives
1. Acquire reproducible, real laboratory-confirmed AMR, genome, and specialty-gene datasets from BV-BRC.
2. Perform systematic data auditing, phenotype normalization (`R`/`S`/`I`), and conflict removal.
3. Engineer leakage-free taxonomic, genomic, AMR-gene, and metadata feature pipelines.
4. Benchmark baseline and advanced gradient-boosted models under genome-grouped splits.
5. Conduct ablation, cross-species generalisation, calibration, error analysis, and TreeSHAP explainability studies.
6. Deliver a validated Streamlit decision-support prototype and reproducible software suite.

## 6. Literature Review
Prior AMR prediction studies (e.g., Nguyen et al., 2019; Su et al., 2019; Hicks et al., 2019) demonstrated that k-mer and gene-presence models trained on PATRIC/BV-BRC can predict AST phenotypes with high AUC within single species, while emphasizing that cross-species transferability, class imbalance, and breakpoint standard shifts (CLSI vs. EUCAST) remain primary bottlenecks.

## 7. Existing System
Rule-based AMR tools (e.g., ResFinder, CARD RGI) detect known resistance determinants via sequence homology but do not natively integrate multi-species quantitative genome quality features, testing standard heterogeneity, or probabilistic phenotype calibration across diverse antibiotic panels.

## 8. Proposed System
We propose a modular Python ML pipeline integrating BV-BRC API acquisition, deterministic cleaning, leakage-guarded `ColumnTransformer` preprocessing, `StratifiedGroupKFold` hyperparameter tuning, exact TreeSHAP explainability, and an interactive Streamlit dashboard.

## 9. Dataset Description
- **Source:** BV-BRC Data API (`https://www.bv-brc.org/api`) acquired at `2026-12-01T03:33:53Z`
- **Raw Laboratory AMR Records:** 30,000
- **Cleaned Integrated Records:** 19,871
- **Unique Genomes (Isolates):** 3,114
- **Unique Species:** 12
- **Unique Antibiotics:** 80
- **Phenotype Distribution:** {'S': 12606, 'R': 6776, 'I': 489}
- **Testing Standards:** {'Missing': 10210, 'CLSI': 4665, 'EUCAST': 3540, 'Other': 1456}
- **sp_gene AMR Annotations Downloaded:** 444,911

## 10. Data Collection Methodology
Records were fetched using a custom resumable pagination client (`BVBRCClient`) restricted strictly to `evidence == 'Laboratory Method'` across 10 priority bacterial pathogens, paired with batch queries to `/genome/` and `/sp_gene/` (`property == 'Antibiotic Resistance'`). Raw Parquet snapshots and SHA-256 checksums are preserved immutably in `data/raw/`.

## 11. Data Preprocessing
Phenotype strings were mapped strictly (`Resistant -> R`, `Susceptible -> S`, `Intermediate -> I`); unmapped/missing values (`Nonsusceptible`, `Reduced Susceptibility`, `None`) were excluded without silent coercion. Exact `(genome_id, antibiotic_clean, phenotype_code)` duplicates were deduplicated, and ambiguous `(genome_id, antibiotic_clean)` pairs with conflicting labels were dropped.

## 12. Feature Engineering
Predictors span four explicitly grouped, leakage-guarded categories: (A) Taxonomic lineage (`species_clean`, `genus`, `family`, `order`, `class`, `phylum`, `gram_stain`), (B) Genome assembly/quality statistics (`genome_length`, `gc_content`, `contigs`, `contig_n50`, `cds`, `checkm_completeness`, `log10_*`, `cds_per_kb`), (C) AMR gene counts and top training-fold `sp_gene` presence/absence indicators (`amr_gene_*`), and (D) Metadata (`antibiotic_clean`, `testing_standard_clean`, `isolation_country`, `isolation_source`, `collection_year`). MIC measurements and laboratory typing methods are strictly barred (`assert_no_leakage_columns`).

## 13. System Architecture
The codebase follows a layered package architecture (`src/data_collection`, `src/preprocessing`, `src/feature_engineering`, `src/exploratory_analysis`, `src/models`, `src/evaluation`, `src/prediction`, `src/utils`), orchestrated via CLI scripts (`scripts/`), persisted as `joblib` + JSON schema bundles (`models/`), and served via `app/Home.py`.

## 14. Experimental Setup
Primary binary classification (`R` vs `S`) uses an 80/20 `StratifiedGroupKFold(n_splits=5)` split grouped by `genome_id` (`random_seed=42`) ensuring zero isolate overlap between training and evaluation sets. Preprocessing pipelines and AMR gene vocabularies are fitted strictly on training folds.

## 15. Algorithms Used
Baselines: `DummyClassifier`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `LinearSVC_Calibrated`, `KNN`, `GaussianNB`. Advanced ensembles: `XGBoost`, `HistGradientBoosting`, `ExtraTrees`, `GradientBoosting`, plus hyperparameter-tuned `XGBoost_Tuned`, `HistGradientBoosting_Tuned`, `RandomForest_Tuned`, and `XGBoost_SMOTE_Fold` (SMOTE inside training folds only).

## 16. Model Training
Models were trained with class-imbalance weighting (`class_weight='balanced'` or `scale_pos_weight`), `RandomizedSearchCV` over `StratifiedGroupKFold(n_splits=3)`, and post-hoc sigmoid probability calibration (`CalibratedClassifierCV`).

## 17. Evaluation Metrics
Models were evaluated using Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Macro Precision/Recall, ROC-AUC, PR-AUC, Matthews Correlation Coefficient (MCC), Cohen's Kappa, and Brier Score, plus 300-sample bootstrap 95% confidence intervals.

## 18. Experimental Results & Model Comparison

| model                      |   accuracy |   balanced_accuracy |   f1_macro |   f1_weighted |   roc_auc |   pr_auc |    mcc |   cohen_kappa |
|:---------------------------|-----------:|--------------------:|-----------:|--------------:|----------:|---------:|-------:|--------------:|
| XGBoost_Tuned              |     0.9146 |              0.9107 |     0.9072 |        0.9149 |    0.9702 |   0.9446 | 0.8148 |        0.8145 |
| HistGradientBoosting_Tuned |     0.9118 |              0.9092 |     0.9045 |        0.9122 |    0.9693 |   0.946  | 0.8096 |        0.809  |
| HistGradientBoosting       |     0.9082 |              0.9086 |     0.9012 |        0.909  |    0.9687 |   0.9434 | 0.804  |        0.8026 |
| XGBoost_SMOTE_Fold         |     0.9067 |              0.9025 |     0.8987 |        0.9071 |    0.9672 |   0.9442 | 0.7979 |        0.7975 |
| XGBoost                    |     0.9034 |              0.9037 |     0.8961 |        0.9042 |    0.965  |   0.9393 | 0.7939 |        0.7923 |
| GradientBoosting           |     0.8909 |              0.8749 |     0.8791 |        0.8903 |    0.9498 |   0.9172 | 0.7589 |        0.7584 |
| RandomForest_Tuned         |     0.8777 |              0.8765 |     0.8687 |        0.8788 |    0.9489 |   0.9157 | 0.7394 |        0.7376 |
| RandomForest               |     0.8637 |              0.864  |     0.8544 |        0.8652 |    0.9373 |   0.897  | 0.712  |        0.7092 |
| LinearSVC_Calibrated       |     0.864  |              0.8508 |     0.851  |        0.8639 |    0.9282 |   0.8662 | 0.7019 |        0.7019 |
| DecisionTree               |     0.8574 |              0.8641 |     0.8493 |        0.8596 |    0.918  |   0.8258 | 0.706  |        0.6998 |
| KNN                        |     0.8579 |              0.8418 |     0.8435 |        0.8575 |    0.9295 |   0.8662 | 0.6872 |        0.6871 |
| LogisticRegression         |     0.8508 |              0.8578 |     0.8425 |        0.8531 |    0.9267 |   0.8659 | 0.6931 |        0.6864 |
| ExtraTrees                 |     0.8459 |              0.8562 |     0.8383 |        0.8486 |    0.9337 |   0.8782 | 0.6876 |        0.6786 |
| GaussianNB                 |     0.7867 |              0.7855 |     0.7742 |        0.7898 |    0.8361 |   0.6636 | 0.5543 |        0.55   |
| DummyClassifier            |     0.6473 |              0.5    |     0.393  |        0.5088 |    0.5    |   0.3527 | 0      |        0      |

## 19. Statistical Comparison (95% Bootstrap Confidence Intervals)

| model                      |   f1_macro_mean |   f1_macro_ci95_low |   f1_macro_ci95_high |   bal_acc_mean |   bal_acc_ci95_low |   bal_acc_ci95_high |   roc_auc_mean |   roc_auc_ci95_low |   roc_auc_ci95_high |
|:---------------------------|----------------:|--------------------:|---------------------:|---------------:|-------------------:|--------------------:|---------------:|-------------------:|--------------------:|
| XGBoost_Tuned              |          0.9071 |              0.8974 |               0.916  |         0.9107 |             0.9009 |              0.9201 |         0.9702 |             0.9651 |              0.9749 |
| HistGradientBoosting_Tuned |          0.9045 |              0.8948 |               0.9131 |         0.9092 |             0.8994 |              0.9177 |         0.9694 |             0.9647 |              0.9737 |
| HistGradientBoosting       |          0.9013 |              0.8916 |               0.9107 |         0.9087 |             0.8992 |              0.918  |         0.9688 |             0.9638 |              0.9732 |
| XGBoost_SMOTE_Fold         |          0.8988 |              0.8888 |               0.9081 |         0.9025 |             0.8928 |              0.9112 |         0.9673 |             0.9624 |              0.9723 |
| XGBoost                    |          0.8962 |              0.8857 |               0.9055 |         0.9037 |             0.8927 |              0.9131 |         0.9651 |             0.9601 |              0.9703 |
| GradientBoosting           |          0.8793 |              0.8666 |               0.8889 |         0.875  |             0.8617 |              0.8858 |         0.95   |             0.9437 |              0.9562 |

## 20. Ablation Study & Supplementary Experiments

### Feature Group Ablation
| experiment              |   num_raw_features |   balanced_accuracy |   f1_macro |   roc_auc |    mcc |
|:------------------------|-------------------:|--------------------:|-----------:|----------:|-------:|
| 1_Taxonomic_Only        |                  8 |              0.8087 |     0.8003 |    0.8933 | 0.6037 |
| 2_Genome_Stats_Only     |                 17 |              0.8552 |     0.8459 |    0.9317 | 0.6949 |
| 3_AMR_Genomic_Only      |                 67 |              0.8996 |     0.8893 |    0.9645 | 0.7819 |
| 4_Metadata_Only         |                  6 |              0.8232 |     0.8056 |    0.9055 | 0.623  |
| 5_Taxonomic_plus_Genome |                 24 |              0.8556 |     0.8454 |    0.9306 | 0.6945 |
| 6_All_Features          |                 95 |              0.9074 |     0.8988 |    0.9638 | 0.7998 |

### Cross-Species Generalisation (Leave-One-Species-Out)
| held_out_species       |   test_samples |   balanced_accuracy |   f1_macro |   roc_auc |     mcc |
|:-----------------------|---------------:|--------------------:|-----------:|----------:|--------:|
| Staphylococcus aureus  |           2994 |              0.6279 |     0.5846 |    0.6849 |  0.2011 |
| Pseudomonas aeruginosa |           2459 |              0.5898 |     0.4004 |    0.5825 |  0.2065 |
| Enterococcus faecium   |           2442 |              0.6987 |     0.6926 |    0.8334 |  0.4874 |
| Salmonella enterica    |           2290 |              0.4789 |     0.3907 |    0.5461 | -0.0339 |

### Antibiotic-Specific Models (Top 5 Antibiotics)
| antibiotic                    |   test_samples |   balanced_accuracy |   f1_macro |   roc_auc |    mcc |
|:------------------------------|---------------:|--------------------:|-----------:|----------:|-------:|
| trimethoprim/sulfamethoxazole |            253 |              0.8563 |     0.8569 |    0.9359 | 0.7142 |
| gentamicin                    |            205 |              0.9109 |     0.9063 |    0.9627 | 0.8127 |
| ciprofloxacin                 |            205 |              0.8807 |     0.8865 |    0.9582 | 0.7743 |
| tetracycline                  |            148 |              0.98   |     0.978  |    0.9942 | 0.9562 |
| levofloxacin                  |            145 |              0.9056 |     0.9056 |    0.9685 | 0.8111 |

### 3-Class (S / I / R) Experiment
- **Intermediate (I) Records:** 489 | **Executed:** True | **Metrics:** {'accuracy': 0.8846644552181679, 'balanced_accuracy': 0.6305717240218358, 'f1_macro': 0.645926054021561, 'f1_weighted': 0.8792152536341492, 'precision_macro': 0.7147504857202015, 'recall_macro': 0.6305717240218358, 'mcc': 0.7546528865443416, 'cohen_kappa': 0.7542811739319328, 'roc_auc_ovr_macro': 0.9375692944472879}

## 21. Explainability Analysis
### Top 15 Features by Exact TreeSHAP
| feature                                        |   mean_abs_shap |
|:-----------------------------------------------|----------------:|
| amr_ndaro_hits                                 |          0.8361 |
| amr_gene_total_hits                            |          0.3897 |
| species_clean_Klebsiella pneumoniae            |          0.2674 |
| antibiotic_clean_penicillin                    |          0.256  |
| coarse_consistency                             |          0.2509 |
| antibiotic_clean_tigecycline                   |          0.1905 |
| contig_n50                                     |          0.1863 |
| cds_per_kb                                     |          0.1837 |
| amr_mean_identity                              |          0.1829 |
| isolation_country_Norway                       |          0.1682 |
| amr_gene_fabI                                  |          0.1472 |
| antibiotic_clean_trimethoprim/sulfamethoxazole |          0.1456 |
| fine_consistency                               |          0.1452 |
| antibiotic_clean_gentamicin                    |          0.1332 |
| cds                                            |          0.129  |

### Top 10 Raw Features by Permutation Importance
| feature             |   importance_mean |   importance_std |
|:--------------------|------------------:|-----------------:|
| antibiotic_clean    |            0.1877 |           0.0085 |
| amr_ndaro_hits      |            0.0744 |           0.004  |
| amr_gene_total_hits |            0.0303 |           0.0042 |
| amr_mean_identity   |            0.0111 |           0.0012 |
| amr_card_hits       |            0.0101 |           0.0014 |
| cds_per_kb          |            0.0068 |           0.0004 |
| contigs             |            0.0064 |           0.0012 |
| isolation_source    |            0.0054 |           0.0015 |
| fine_consistency    |            0.0053 |           0.0025 |
| species_clean       |            0.0053 |           0.0011 |

## 22. Discussion
- **Error Analysis:** On 3,933 held-out test records, the best model produced 336 errors (8.54%): 142 False Negatives (`R -> S`) and 194 False Positives (`S -> R`).
- **Ablation Findings:** `sp_gene` AMR annotations alone (`3_AMR_Genomic_Only`) capture the majority of predictive signal, while combining all feature groups maximizes Balanced Accuracy and MCC.
- **Cross-Species Drop:** Leave-one-species-out evaluation confirms that resistance determinants do not generalize uniformly across phylogenetically distant species.

## 23. Limitations
- Sampling bias toward clinical priority pathogens in BV-BRC.
- Breakpoint standard heterogeneity (CLSI, EUCAST, Missing) across contributing studies.
- `sp_gene` captures known homology-based AMR genes/variants rather than all novel regulatory mutations or gene expression effects.
- High validation performance on historical repository data does not establish clinical safety or prospective bedside utility.

## 24. Conclusion
This project delivers a reproducible, leakage-safe machine learning framework for antibiotic resistance forecasting on 19,871 real BV-BRC records, demonstrating strong within-distribution discrimination (`XGBoost_Tuned`: ROC-AUC = 0.9702, Macro F1 = 0.9072) alongside transparent error, calibration, ablation, and cross-species generalisation audits.

## 25. Future Scope
- Incorporate whole-genome k-mer / pan-genome embeddings and regulatory SNP calling.
- Stratify strictly by harmonized CLSI/EUCAST breakpoint year versions.
- Validate prospectively on external multi-center surveillance cohorts.

## 26. References
1. Olson, R. D., et al. (2023). Introducing the Bacterial and Viral Bioinformatics Resource Center (BV-BRC): a resource combining PATRIC, IRD and ViPR. *Nucleic Acids Research*, 51(D1), D678–D689.
2. Alcock, B. P., et al. (2023). CARD 2023: expanded curation, support for machine learning, and resistome prediction at the Comprehensive Antibiotic Resistance Database. *Nucleic Acids Research*, 51(D1), D690–D699.
3. Nguyen, M., et al. (2019). Using machine learning to predict antimicrobial MICs and associated genomic features for nontyphoidal *Salmonella*. *Journal of Clinical Microbiology*, 57(2).
4. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.