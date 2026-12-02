"""Advanced ensemble and gradient boosting models for AMR prediction."""

from __future__ import annotations

from typing import Any, Dict

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from xgboost import XGBClassifier


def get_advanced_models(
    random_seed: int = 42,
    scale_pos_weight: float = 1.0,
    n_classes: int = 2,
) -> Dict[str, Any]:
    """Return dictionary of advanced tree/boosting estimators."""
    xgb_kwargs: Dict[str, Any] = {
        "n_estimators": 250,
        "max_depth": 6,
        "learning_rate": 0.08,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": random_seed,
        "n_jobs": 1,
        "tree_method": "hist",
    }
    if n_classes == 2:
        xgb_kwargs["objective"] = "binary:logistic"
        xgb_kwargs["eval_metric"] = "logloss"
        xgb_kwargs["scale_pos_weight"] = scale_pos_weight
    else:
        xgb_kwargs["objective"] = "multi:softprob"
        xgb_kwargs["eval_metric"] = "mlogloss"

    return {
        "XGBoost": XGBClassifier(**xgb_kwargs),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=8,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=random_seed,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            random_state=random_seed,
        ),
    }

