"""Tests for model training, serialization, loading, and prediction validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.feature_engineering.feature_pipeline import build_preprocessor
from src.models.model_registry import load_model_bundle, save_model_bundle
from src.prediction.inference import AMRPredictor
from src.utils.helpers import save_json


def test_model_save_load_and_inference(tmp_path):
    # Synthetic fixture for end-to-end software serialization & inference testing only
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "species_clean": rng.choice(["Escherichia coli", "Klebsiella pneumoniae"], size=n),
            "antibiotic_clean": rng.choice(["ciprofloxacin", "ampicillin"], size=n),
            "testing_standard_clean": ["CLSI"] * n,
            "genome_length": rng.normal(5000000, 300000, size=n),
            "gc_content": rng.normal(52.0, 3.0, size=n),
        }
    )
    y = rng.integers(0, 2, size=n)

    num_cols = ["genome_length", "gc_content"]
    cat_cols = ["species_clean", "antibiotic_clean", "testing_standard_clean"]
    pre = build_preprocessor(num_cols, cat_cols, min_category_freq=2)
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(df[num_cols + cat_cols], y)

    save_model_bundle(
        pipe,
        "best_amr_model",
        tmp_path,
        metadata={"model_name": "LogisticRegression", "numeric_cols": num_cols, "categorical_cols": cat_cols},
    )
    save_json(
        {
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols,
            "species_options": ["Escherichia coli", "Klebsiella pneumoniae"],
            "antibiotic_options": ["ciprofloxacin", "ampicillin"],
            "allowed_amr_genes": [],
        },
        tmp_path / "feature_schema.json",
    )

    loaded = load_model_bundle("best_amr_model", tmp_path)
    assert loaded["metadata"]["model_name"] == "LogisticRegression"

    predictor = AMRPredictor(tmp_path, bundle_name="best_amr_model")
    out = predictor.predict_single(
        {
            "species_clean": "Escherichia coli",
            "antibiotic_clean": "ciprofloxacin",
            "testing_standard_clean": "CLSI",
            "genome_length": 5000000,
            "gc_content": 50.8,
        }
    )
    assert out["predicted_code"] in {"R", "S"}
    assert 0.0 <= out["probability_resistant"] <= 1.0

    # Invalid GC content must raise ValueError
    with pytest.raises(ValueError, match="GC content"):
        predictor.predict_single(
            {
                "species_clean": "Escherichia coli",
                "antibiotic_clean": "ciprofloxacin",
                "gc_content": 150.0,
            }
        )

