"""Train, tune, evaluate, and explain all AMR prediction models."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.models.training import run_full_experiments
from src.utils.config import ensure_project_dirs, load_config, resolve_path
from src.utils.logging_config import setup_logging


def main() -> None:
    cfg = load_config()
    ensure_project_dirs(cfg)
    log_path = resolve_path(cfg["paths"]["logs_dir"]) / "train_models.log"
    logger = setup_logging("amr_pipeline", log_file=log_path)

    processed_path = resolve_path(cfg["paths"]["data_processed"]) / "amr_integrated.parquet"
    sp_gene_path = resolve_path(cfg["paths"]["data_raw"]) / "bvbrc_sp_gene_amr_raw.parquet"

    if not processed_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {processed_path}. Run scripts/run_pipeline.py first.")

    integrated_df = pd.read_parquet(processed_path)
    sp_gene_df = (
        pd.read_parquet(sp_gene_path, columns=["genome_id", "gene"])
        if sp_gene_path.exists()
        else pd.DataFrame()
    )

    logger.info("Starting full ML training & research experiments on %d rows...", len(integrated_df))
    summary = run_full_experiments(integrated_df, sp_gene_df, cfg)
    logger.info("Training complete! Summary: %s", summary)


if __name__ == "__main__":
    main()

