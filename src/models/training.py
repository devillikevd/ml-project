"""End-to-end training, evaluation, ablation, and cross-species experiments."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluation.error_analysis import analyze_errors
from src.evaluation.explainability import (
    compute_permutation_importance_df,
    compute_xgboost_treeshap,
    plot_global_shap_summary,
    plot_partial_dependence_grid,
    plot_permutation_importance,
)
from src.evaluation.metrics import (
    compute_bootstrap_ci,
    compute_classification_metrics,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_pr_curves,
    plot_threshold_analysis,
)
from src.evaluation.validation import stratified_group_train_test_split
from src.feature_engineering.feature_pipeline import build_preprocessor, select_features_by_groups
from src.feature_engineering.genomic_features import add_derived_genomic_features, build_amr_gene_matrix
from src.feature_engineering.metadata_features import get_feature_dictionary
from src.models.advanced_models import get_advanced_models
from src.models.baseline_models import get_baseline_models
from src.models.model_registry import save_model_bundle
from src.models.tuning import build_smote_pipeline, tune_top_models
from src.utils.config import resolve_path
from src.utils.helpers import save_json, set_global_seed

logger = logging.getLogger("amr_pipeline.training")


def prepare_modeling_dataframe(
    integrated_df: pd.DataFrame,
    sp_gene_df: pd.DataFrame,
    train_genome_ids: List[str] | None = None,
    top_n_genes: int = 50,
    allowed_genes: List[str] | None = None,
) -> tuple[pd.DataFrame, List[str]]:
    """Add derived genomic features and AMR gene presence/absence matrix."""
    df = add_derived_genomic_features(integrated_df)
    all_genomes = sorted(df["genome_id"].astype(str).unique().tolist())

    if allowed_genes is None:
        # Compute top genes strictly on train_genome_ids if provided
        ref_genomes = train_genome_ids if train_genome_ids is not None else all_genomes
        gene_mat_ref = build_amr_gene_matrix(sp_gene_df, ref_genomes, top_n_genes=top_n_genes)
        allowed_genes = [c.replace("amr_gene_", "", 1) for c in gene_mat_ref.columns if c.startswith("amr_gene_")]

    gene_mat = build_amr_gene_matrix(
        sp_gene_df,
        all_genomes,
        top_n_genes=top_n_genes,
        allowed_genes=allowed_genes,
    )
    df = df.merge(gene_mat, on="genome_id", how="left")
    gene_cols = [c for c in df.columns if c.startswith("amr_gene_")]
    for c in gene_cols:
        df[c] = df[c].fillna(0).astype(int)
    return df, allowed_genes


def run_full_experiments(
    integrated_df: pd.DataFrame,
    sp_gene_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all primary, tuned, ablation, cross-species, and antibiotic-specific experiments."""
    seed = int(cfg.get("project", {}).get("random_seed", 42))
    set_global_seed(seed)

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    exp_dir = resolve_path(cfg["paths"]["experiments_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Filter to binary R vs S for primary supervised task (keep Intermediate for separate 3-class check)
    bin_df = integrated_df[integrated_df["phenotype_code"].isin(["R", "S"])].copy().reset_index(drop=True)
    bin_df["target"] = (bin_df["phenotype_code"] == "R").astype(int)

    # Group-aware stratified 80/20 split BEFORE any gene-vocabulary selection!
    train_idx, test_idx = stratified_group_train_test_split(
        bin_df, target_col="target", group_col="genome_id", n_splits=5, random_seed=seed
    )
    train_genomes = sorted(bin_df.iloc[train_idx]["genome_id"].astype(str).unique().tolist())
    top_n_genes = int(cfg.get("feature_engineering", {}).get("top_amr_genes", 50))

    # Build leakage-safe features (gene vocabulary learned ONLY on train_genomes)
    bin_feat_df, allowed_genes = prepare_modeling_dataframe(
        bin_df, sp_gene_df, train_genome_ids=train_genomes, top_n_genes=top_n_genes
    )

    all_groups = ["taxonomic", "genome_stats", "amr_genomic", "metadata"]
    num_cols, cat_cols = select_features_by_groups(bin_feat_df, all_groups, include_antibiotic=True)
    feature_cols = num_cols + cat_cols

    # Save feature dictionary & schema
    gene_cols = [f"amr_gene_{g}" for g in allowed_genes]
    save_json(get_feature_dictionary(gene_cols), exp_dir / "feature_dictionary.json")
    save_json(
        {
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols,
            "allowed_amr_genes": allowed_genes,
            "species_options": sorted(bin_feat_df["species_clean"].unique().tolist()),
            "antibiotic_options": sorted(bin_feat_df["antibiotic_clean"].unique().tolist()),
            "testing_standard_options": sorted(bin_feat_df["testing_standard_clean"].unique().tolist()),
            "isolation_country_options": sorted(bin_feat_df["isolation_country"].value_counts().head(25).index.tolist())
            if "isolation_country" in bin_feat_df.columns
            else [],
            "isolation_source_options": sorted(bin_feat_df["isolation_source"].value_counts().head(20).index.tolist())
            if "isolation_source" in bin_feat_df.columns
            else [],
        },
        models_dir / "feature_schema.json",
    )

    train_df = bin_feat_df.iloc[train_idx].reset_index(drop=True)
    test_df = bin_feat_df.iloc[test_idx].reset_index(drop=True)
    X_train, y_train = train_df[feature_cols], train_df["target"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["target"].to_numpy()
    groups_train = train_df["genome_id"].astype(str).to_numpy()

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    logger.info(
        "Primary Binary Split: train=%d (R=%d, S=%d), test=%d (R=%d, S=%d), scale_pos_weight=%.2f",
        len(train_df), n_pos, n_neg, len(test_df), int((y_test == 1).sum()), int((y_test == 0).sum()), scale_pos_weight,
    )

    # 2. Train & Evaluate All Baseline + Advanced Models
    all_estimators = {}
    all_estimators.update(get_baseline_models(random_seed=seed))
    all_estimators.update(get_advanced_models(random_seed=seed, scale_pos_weight=scale_pos_weight, n_classes=2))

    import gc

    comparison_rows: List[Dict[str, Any]] = []
    model_preds: Dict[str, np.ndarray] = {}
    model_probs: Dict[str, np.ndarray] = {}
    best_model_name = ""
    best_f1 = -1.0
    best_pipeline: Any = None
    xgb_pipe: Any = None

    def _eval_and_track(m_name: str, m_pipe: Any, cv_score: float | None = None) -> None:
        nonlocal best_model_name, best_f1, best_pipeline, xgb_pipe
        y_p = m_pipe.predict(X_test)
        y_pr = m_pipe.predict_proba(X_test) if hasattr(m_pipe, "predict_proba") else None
        metrics = compute_classification_metrics(y_test, y_p, y_prob=y_pr)
        metrics["model"] = m_name
        if cv_score is not None:
            metrics["cv_f1_macro"] = cv_score
        comparison_rows.append(metrics)
        model_preds[m_name] = y_p
        if y_pr is not None and m_name != "DummyClassifier":
            model_probs[m_name] = y_pr
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_model_name = m_name
            best_pipeline = m_pipe
        if m_name in {"XGBoost", "XGBoost_Tuned"}:
            xgb_pipe = m_pipe
        logger.info(
            "Model %-22s | F1-Macro=%.4f | BalAcc=%.4f | ROC-AUC=%.4f | MCC=%.4f",
            m_name,
            metrics["f1_macro"],
            metrics["balanced_accuracy"],
            metrics.get("roc_auc", float("nan")),
            metrics["mcc"],
        )

    for name, est in all_estimators.items():
        pre = build_preprocessor(num_cols, cat_cols)
        pipe = Pipeline([("pre", pre), ("clf", est)])
        pipe.fit(X_train, y_train)
        _eval_and_track(name, pipe)
        del pipe
        gc.collect()

    # 3. Hyperparameter Tuning on Top Candidates
    tuned_results = tune_top_models(
        X_train,
        y_train,
        groups_train,
        preprocessor=build_preprocessor(num_cols, cat_cols),
        random_seed=seed,
        n_iter=int(cfg.get("modeling", {}).get("tuning_n_iter", 8)),
        cv_folds=3,
        scale_pos_weight=scale_pos_weight,
    )
    for t_name, t_info in tuned_results.items():
        _eval_and_track(t_name, t_info["best_estimator"], cv_score=t_info["best_cv_f1_macro"])
    del tuned_results
    gc.collect()

    # 4. SMOTE vs Class-Weight Comparison (XGBoost with SMOTE inside pipeline)
    from xgboost import XGBClassifier

    smote_xgb = build_smote_pipeline(
        build_preprocessor(num_cols, cat_cols),
        XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        ),
        random_seed=seed,
    )
    smote_xgb.fit(X_train, y_train)
    _eval_and_track("XGBoost_SMOTE_Fold", smote_xgb)
    del smote_xgb
    gc.collect()

    comp_df = pd.DataFrame(comparison_rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    comp_df.to_csv(exp_dir / "model_comparison.csv", index=False)

    best_pred = model_preds[best_model_name]
    best_prob = model_probs[best_model_name]

    # Calibrated version of best model (using shuffled StratifiedKFold to avoid species-ordered slices)
    cal_pipe = CalibratedClassifierCV(
        best_pipeline,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        method="sigmoid",
    )
    cal_pipe.fit(X_train, y_train)
    cal_prob = cal_pipe.predict_proba(X_test)
    cal_pred = (cal_prob[:, 1] >= 0.5).astype(int)
    cal_metrics = compute_classification_metrics(y_test, cal_pred, y_prob=cal_prob)

    # Save best pipeline & calibrated pipeline
    save_model_bundle(
        best_pipeline,
        "best_amr_model",
        models_dir,
        metadata={
            "model_name": best_model_name,
            "task": "binary_R_vs_S",
            "classes": ["S", "R"],
            "feature_groups": all_groups,
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols,
            "validation_strategy": "StratifiedGroupKFold(n_splits=5, group=genome_id)",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "metrics_test": comp_df.iloc[0].to_dict(),
            "random_seed": seed,
        },
    )
    save_model_bundle(
        cal_pipe,
        "best_amr_model_calibrated",
        models_dir,
        metadata={
            "model_name": f"{best_model_name}_Calibrated",
            "task": "binary_R_vs_S_calibrated",
            "classes": ["S", "R"],
            "metrics_test": cal_metrics,
            "random_seed": seed,
        },
    )

    # 5. Evaluation Plots, Threshold Analysis & Bootstrap 95% CIs
    plot_model_comparison(comp_df, figures_dir / "13_model_comparison.png")
    plot_confusion_matrix(
        y_test,
        best_pred,
        class_names=["Susceptible (S)", "Resistant (R)"],
        title=f"Confusion Matrix — {best_model_name}",
        out_path=figures_dir / "14_best_model_confusion_matrix.png",
    )
    top_curve_models = {k: model_probs[k] for k in comp_df["model"].head(5) if k in model_probs}
    plot_roc_pr_curves(y_test, top_curve_models, figures_dir / "15_roc_pr_curves.png")
    cal_compare = {best_model_name: best_prob, f"{best_model_name}_Calibrated": cal_prob}
    plot_calibration_curve(y_test, cal_compare, figures_dir / "16_calibration_curve.png")

    _, thr_df = plot_threshold_analysis(y_test, best_prob, figures_dir / "20_threshold_analysis.png")
    thr_df.to_csv(exp_dir / "threshold_analysis.csv", index=False)

    ci_rows = []
    for m_name in comp_df["model"].head(6).tolist():
        if m_name in model_preds:
            m_pred = model_preds[m_name]
            m_prob = model_probs.get(m_name)
            ci = compute_bootstrap_ci(y_test, m_pred, y_prob=m_prob, n_bootstrap=300, random_seed=seed)
            ci_rows.append(
                {
                    "model": m_name,
                    "f1_macro_mean": ci["f1_macro"]["mean"],
                    "f1_macro_ci95_low": ci["f1_macro"]["ci95_low"],
                    "f1_macro_ci95_high": ci["f1_macro"]["ci95_high"],
                    "bal_acc_mean": ci["balanced_accuracy"]["mean"],
                    "bal_acc_ci95_low": ci["balanced_accuracy"]["ci95_low"],
                    "bal_acc_ci95_high": ci["balanced_accuracy"]["ci95_high"],
                    "roc_auc_mean": ci.get("roc_auc", {}).get("mean"),
                    "roc_auc_ci95_low": ci.get("roc_auc", {}).get("ci95_low"),
                    "roc_auc_ci95_high": ci.get("roc_auc", {}).get("ci95_high"),
                }
            )
    pd.DataFrame(ci_rows).to_csv(exp_dir / "bootstrap_confidence_intervals.csv", index=False)
    gc.collect()

    # Co-resistance correlation analysis across top 12 antibiotics
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    top12_ab = bin_df["antibiotic_clean"].value_counts().head(12).index.tolist()
    co_sub = bin_df[bin_df["antibiotic_clean"].isin(top12_ab)]
    co_piv = co_sub.pivot_table(index="genome_id", columns="antibiotic_clean", values="target", aggfunc="mean")
    co_corr = co_piv.corr(min_periods=20)
    co_corr.to_csv(exp_dir / "coresistance_matrix.csv")
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(co_corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Co-Resistance Correlation Matrix Across Top 12 Antibiotics (Phi / Pearson on Shared Genomes)")
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(figures_dir / "21_coresistance_heatmap.png", dpi=150)
    plt.close(fig)

    # 6. Error Analysis
    err_summary = analyze_errors(test_df, y_test, best_pred, y_prob=best_prob)
    save_json(err_summary, exp_dir / "error_analysis.json")

    # 7. Explainability (Permutation Importance + Exact XGBoost TreeSHAP)
    perm_df = compute_permutation_importance_df(best_pipeline, X_test, y_test, n_repeats=5, random_seed=seed)
    perm_df.to_csv(exp_dir / "permutation_importance.csv", index=False)
    plot_permutation_importance(perm_df, figures_dir / "17_permutation_importance.png")

    sample_n = min(1500, len(X_test))
    shap_vals, feat_names, _ = compute_xgboost_treeshap(xgb_pipe, X_test.iloc[:sample_n])
    _, shap_imp_df = plot_global_shap_summary(shap_vals, feat_names, figures_dir / "18_treeshap_summary.png")
    shap_imp_df.to_csv(exp_dir / "treeshap_importance.csv", index=False)

    plot_partial_dependence_grid(
        best_pipeline,
        X_test.iloc[: min(1000, len(X_test))],
        features=["amr_gene_total_hits", "amr_unique_genes", "gc_content", "genome_length"],
        out_path=figures_dir / "22_partial_dependence.png",
    )

    # 8. Ablation Study across feature groups
    ablation_configs = {
        "1_Taxonomic_Only": ["taxonomic"],
        "2_Genome_Stats_Only": ["genome_stats"],
        "3_AMR_Genomic_Only": ["amr_genomic"],
        "4_Metadata_Only": ["metadata"],
        "5_Taxonomic_plus_Genome": ["taxonomic", "genome_stats"],
        "6_All_Features": ["taxonomic", "genome_stats", "amr_genomic", "metadata"],
    }
    ablation_rows: List[Dict[str, Any]] = []
    from xgboost import XGBClassifier

    for ab_name, grp_list in ablation_configs.items():
        n_c, c_c = select_features_by_groups(bin_feat_df, grp_list, include_antibiotic=True)
        pre_ab = build_preprocessor(n_c, c_c)
        clf_ab = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
        pipe_ab = Pipeline([("pre", pre_ab), ("clf", clf_ab)])
        pipe_ab.fit(train_df[n_c + c_c], y_train)
        p_ab = pipe_ab.predict(test_df[n_c + c_c])
        pr_ab = pipe_ab.predict_proba(test_df[n_c + c_c])
        m_ab = compute_classification_metrics(y_test, p_ab, y_prob=pr_ab)
        m_ab["experiment"] = ab_name
        m_ab["num_raw_features"] = len(n_c) + len(c_c)
        ablation_rows.append(m_ab)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(exp_dir / "ablation_study.csv", index=False)

    # 9. Cross-Species Generalisation Experiment (Leave-2-Species-Out)
    top_species = bin_feat_df["species_clean"].value_counts().head(6).index.tolist()
    cross_rows: List[Dict[str, Any]] = []
    for held_out_sp in top_species[:4]:
        tr_sp = bin_feat_df[bin_feat_df["species_clean"] != held_out_sp]
        te_sp = bin_feat_df[bin_feat_df["species_clean"] == held_out_sp]
        n_cs, c_cs = select_features_by_groups(bin_feat_df, ["genome_stats", "amr_genomic", "metadata"], include_antibiotic=True, exclude_species=True)
        pre_cs = build_preprocessor(n_cs, c_cs)
        clf_cs = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
        pipe_cs = Pipeline([("pre", pre_cs), ("clf", clf_cs)])
        pipe_cs.fit(tr_sp[n_cs + c_cs], tr_sp["target"].to_numpy())
        p_cs = pipe_cs.predict(te_sp[n_cs + c_cs])
        pr_cs = pipe_cs.predict_proba(te_sp[n_cs + c_cs])
        m_cs = compute_classification_metrics(te_sp["target"].to_numpy(), p_cs, y_prob=pr_cs)
        m_cs["held_out_species"] = held_out_sp
        m_cs["test_samples"] = int(len(te_sp))
        cross_rows.append(m_cs)
    pd.DataFrame(cross_rows).to_csv(exp_dir / "cross_species_generalisation.csv", index=False)

    # 10. Antibiotic-Specific Models (Top 5 antibiotics with >= 30 R and >= 30 S)
    ab_counts = (
        bin_feat_df.groupby("antibiotic_clean")["target"]
        .agg(total="size", r="sum")
        .assign(s=lambda d: d["total"] - d["r"])
        .query("r >= 30 and s >= 30")
        .sort_values("total", ascending=False)
    )
    ab_model_rows: List[Dict[str, Any]] = []
    n_ab, c_ab = select_features_by_groups(bin_feat_df, ["taxonomic", "genome_stats", "amr_genomic"], include_antibiotic=False)
    for ab_name in ab_counts.head(5).index.tolist():
        sub = bin_feat_df[bin_feat_df["antibiotic_clean"] == ab_name].reset_index(drop=True)
        if sub["genome_id"].nunique() < 20:
            continue
        tr_i, te_i = stratified_group_train_test_split(sub, "target", "genome_id", n_splits=5, random_seed=seed)
        pre_s = build_preprocessor(n_ab, c_ab, min_category_freq=3)
        clf_s = XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.08,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
        pipe_s = Pipeline([("pre", pre_s), ("clf", clf_s)])
        pipe_s.fit(sub.iloc[tr_i][n_ab + c_ab], sub.iloc[tr_i]["target"].to_numpy())
        y_te_s = sub.iloc[te_i]["target"].to_numpy()
        p_te_s = pipe_s.predict(sub.iloc[te_i][n_ab + c_ab])
        pr_te_s = pipe_s.predict_proba(sub.iloc[te_i][n_ab + c_ab])
        m_s = compute_classification_metrics(y_te_s, p_te_s, y_prob=pr_te_s)
        m_s["antibiotic"] = ab_name
        m_s["test_samples"] = int(len(te_i))
        ab_model_rows.append(m_s)
    pd.DataFrame(ab_model_rows).to_csv(exp_dir / "antibiotic_specific_models.csv", index=False)

    # 11. 3-Class (R/S/I) Experiment if Intermediate has >= 50 records
    import gc
    gc.collect()
    i_count = int((integrated_df["phenotype_code"] == "I").sum())
    multiclass_summary: Dict[str, Any] = {"intermediate_records": i_count, "executed": False}
    if i_count >= 50:
        mc_df, _ = prepare_modeling_dataframe(
            integrated_df[integrated_df["phenotype_code"].isin(["R", "S", "I"])].copy().reset_index(drop=True),
            sp_gene_df,
            train_genome_ids=train_genomes,
            allowed_genes=allowed_genes,
        )
        label_map = {"S": 0, "I": 1, "R": 2}
        mc_df["target_mc"] = mc_df["phenotype_code"].map(label_map)
        tr_mc, te_mc = stratified_group_train_test_split(mc_df, "target_mc", "genome_id", n_splits=5, random_seed=seed)
        pre_mc = build_preprocessor(num_cols, cat_cols)
        clf_mc = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
        )
        pipe_mc = Pipeline([("pre", pre_mc), ("clf", clf_mc)])
        pipe_mc.fit(mc_df.iloc[tr_mc][feature_cols], mc_df.iloc[tr_mc]["target_mc"].to_numpy())
        y_te_mc = mc_df.iloc[te_mc]["target_mc"].to_numpy()
        p_te_mc = pipe_mc.predict(mc_df.iloc[te_mc][feature_cols])
        pr_te_mc = pipe_mc.predict_proba(mc_df.iloc[te_mc][feature_cols])
        mc_metrics = compute_classification_metrics(y_te_mc, p_te_mc, y_prob=pr_te_mc)
        plot_confusion_matrix(
            y_te_mc,
            p_te_mc,
            class_names=["Susceptible (S)", "Intermediate (I)", "Resistant (R)"],
            title="3-Class (S/I/R) Confusion Matrix — XGBoost",
            out_path=figures_dir / "19_multiclass_confusion_matrix.png",
        )
        multiclass_summary = {"intermediate_records": i_count, "executed": True, "metrics": mc_metrics}
    save_json(multiclass_summary, exp_dir / "multiclass_rsi_experiment.json")

    return {
        "best_model": best_model_name,
        "comparison_rows": len(comp_df),
        "calibrated_metrics": cal_metrics,
        "multiclass_summary": multiclass_summary,
    }

