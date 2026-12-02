"""Baseline classification models for AMR phenotype prediction."""

from __future__ import annotations

from typing import Any, Dict

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def get_baseline_models(random_seed: int = 42) -> Dict[str, Any]:
    """Return dictionary of baseline scikit-learn estimators."""
    return {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_seed,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_seed,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=1,
        ),
        "LinearSVC_Calibrated": CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                max_iter=3000,
                random_state=random_seed,
            ),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=random_seed),
            method="sigmoid",
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15, n_jobs=1),
        "GaussianNB": GaussianNB(),
    }

