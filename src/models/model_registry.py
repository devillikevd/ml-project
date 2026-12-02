"""Model registry for saving and loading versioned model bundles and metadata."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.utils.helpers import save_json, utc_now_iso


def collect_software_versions() -> Dict[str, str]:
    """Record exact software versions for reproducibility."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "joblib": joblib.__version__,
    }


def save_model_bundle(
    pipeline: Any,
    bundle_name: str,
    models_dir: Path | str,
    metadata: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Save a trained sklearn Pipeline and its JSON metadata side-by-side."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / f"{bundle_name}.joblib"
    meta_path = out_dir / f"{bundle_name}_metadata.json"

    full_meta = {
        "bundle_name": bundle_name,
        "saved_at_utc": utc_now_iso(),
        "software_versions": collect_software_versions(),
        **metadata,
    }
    joblib.dump(pipeline, model_path, compress=3)
    save_json(full_meta, meta_path)
    return model_path, meta_path


def load_model_bundle(bundle_name: str, models_dir: Path | str) -> Dict[str, Any]:
    """Load a saved model pipeline and its metadata from trusted local directory."""
    out_dir = Path(models_dir)
    model_path = out_dir / f"{bundle_name}.joblib"
    meta_path = out_dir / f"{bundle_name}_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")

    import json

    with meta_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    pipeline = joblib.load(model_path)
    return {"pipeline": pipeline, "metadata": metadata}
