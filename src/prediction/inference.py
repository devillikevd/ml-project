"""Inference wrapper for predicting antibiotic resistance phenotypes with explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.feature_engineering.genomic_features import add_derived_genomic_features
from src.models.model_registry import load_model_bundle
from src.prediction.prediction_validator import validate_prediction_inputs
from src.utils.helpers import load_json


class AMRPredictor:
    """Loads saved AMR pipeline and schema to produce validated predictions."""

    def __init__(self, models_dir: Path | str, bundle_name: str = "best_amr_model") -> None:
        self.models_dir = Path(models_dir)
        bundle = load_model_bundle(bundle_name, self.models_dir)
        self.pipeline = bundle["pipeline"]
        self.metadata = bundle["metadata"]
        schema_path = self.models_dir / "feature_schema.json"
        self.schema = load_json(schema_path) if schema_path.exists() else {}

    def predict_single(self, raw_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate inputs, construct feature row, and return phenotype + probabilities."""
        val = validate_prediction_inputs(raw_inputs, self.schema)
        if not val.valid:
            raise ValueError("; ".join(val.errors))

        row = dict(raw_inputs)
        df = pd.DataFrame([row])
        df = add_derived_genomic_features(df)

        num_cols: List[str] = self.schema.get("numeric_cols", self.metadata.get("numeric_cols", []))
        cat_cols: List[str] = self.schema.get("categorical_cols", self.metadata.get("categorical_cols", []))

        for c in num_cols:
            if c not in df.columns:
                df[c] = np.nan
        for c in cat_cols:
            if c not in df.columns:
                df[c] = "Missing"

        X = df[num_cols + cat_cols]
        pred_code = int(self.pipeline.predict(X)[0])
        prob_r: Optional[float] = None
        prob_s: Optional[float] = None
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba(X)[0]
            prob_s = float(probs[0])
            prob_r = float(probs[1])

        label = "Resistant (R)" if pred_code == 1 else "Susceptible (S)"
        confidence = max(prob_r, prob_s) if (prob_r is not None and prob_s is not None) else None

        return {
            "predicted_phenotype": label,
            "predicted_code": "R" if pred_code == 1 else "S",
            "probability_resistant": prob_r,
            "probability_susceptible": prob_s,
            "confidence": confidence,
            "warnings": val.warnings,
            "model_name": self.metadata.get("model_name"),
            "saved_at_utc": self.metadata.get("saved_at_utc"),
            "top_shap_contributions": self._explain_row(X),
        }

    def _explain_row(self, X: pd.DataFrame, top_k: int = 10) -> List[Dict[str, Any]]:
        """Compute exact TreeSHAP feature contributions for a single input row if supported."""
        try:
            from src.evaluation.explainability import compute_xgboost_treeshap

            if hasattr(self.pipeline, "named_steps") and "clf" in self.pipeline.named_steps:
                clf = self.pipeline.named_steps["clf"]
                if hasattr(clf, "get_booster"):
                    shap_vals, feat_names, _ = compute_xgboost_treeshap(self.pipeline, X)
                    row_vals = shap_vals[0]
                    order = np.argsort(np.abs(row_vals))[::-1][:top_k]
                    return [
                        {"feature": feat_names[i], "shap_value": round(float(row_vals[i]), 4)}
                        for i in order
                    ]
        except Exception:
            pass
        return []

