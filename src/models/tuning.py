"""Hyperparameter tuning and SMOTE-vs-class-weight comparison with group CV."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

logger = logging.getLogger("amr_pipeline.tuning")


def tune_top_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    preprocessor: Any,
    random_seed: int = 42,
    n_iter: int = 10,
    cv_folds: int = 3,
    scale_pos_weight: float = 1.0,
) -> Dict[str, Dict[str, Any]]:
    """Run group-aware RandomizedSearchCV on top candidate models."""
    cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    results: Dict[str, Dict[str, Any]] = {}

    candidates = {
        "XGBoost_Tuned": (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                tree_method="hist",
                random_state=random_seed,
                n_jobs=1,
            ),
            {
                "clf__n_estimators": [150, 250, 350],
                "clf__max_depth": [4, 6, 8],
                "clf__learning_rate": [0.03, 0.08, 0.12],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
            },
        ),
        "HistGradientBoosting_Tuned": (
            HistGradientBoostingClassifier(
                class_weight="balanced",
                random_state=random_seed,
            ),
            {
                "clf__max_iter": [150, 250, 350],
                "clf__max_depth": [6, 8, 12, None],
                "clf__learning_rate": [0.03, 0.08, 0.12],
                "clf__min_samples_leaf": [10, 20, 40],
            },
        ),
        "RandomForest_Tuned": (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=random_seed,
                n_jobs=1,
            ),
            {
                "clf__n_estimators": [120, 180, 240],
                "clf__max_depth": [12, 16, 20],
                "clf__min_samples_leaf": [1, 3, 5],
            },
        ),
    }

    import gc
    for name, (est, param_dist) in candidates.items():
        pipe = Pipeline([("pre", preprocessor), ("clf", est)])
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="f1_macro",
            cv=cv,
            random_state=random_seed,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=groups_train)
        results[name] = {
            "best_estimator": search.best_estimator_,
            "best_params": search.best_params_,
            "best_cv_f1_macro": float(search.best_score_),
        }
        logger.info("Tuned %s: CV f1_macro=%.4f params=%s", name, search.best_score_, search.best_params_)
        gc.collect()

    return results


def build_smote_pipeline(preprocessor: Any, estimator: Any, random_seed: int = 42) -> ImbPipeline:
    """Wrap preprocessor + SMOTE + estimator so SMOTE runs ONLY inside training folds."""
    return ImbPipeline(
        steps=[
            ("pre", preprocessor),
            ("smote", SMOTE(random_state=random_seed)),
            ("clf", estimator),
        ]
    )

