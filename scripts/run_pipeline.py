"""Run preprocessing, data integration, audit, and EDA visualization pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.exploratory_analysis.statistical_analysis import run_data_audit
from src.exploratory_analysis.visualizations import generate_eda_figures
from src.preprocessing.data_integration import integrate_datasets
from src.utils.config import ensure_project_dirs, load_config, resolve_path
from src.utils.logging_config import setup_logging


def main() -> None:
    cfg = load_config()
    ensure_project_dirs(cfg)
    log_path = resolve_path(cfg["paths"]["logs_dir"]) / "run_pipeline.log"
    logger = setup_logging("amr_pipeline", log_file=log_path)

    logger.info("Running preprocessing and data integration...")
    integrated_df, metadata = integrate_datasets(cfg)

    raw_amr = pd.read_parquet(resolve_path(cfg["paths"]["data_raw"]) / "bvbrc_genome_amr_raw.parquet")
    logger.info("Running statistical data audit...")
    audit = run_data_audit(integrated_df, raw_amr_df=raw_amr, cfg=cfg)

    logger.info("Generating EDA figures...")
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    figs = generate_eda_figures(integrated_df, figures_dir)
    logger.info("Pipeline complete. Rows=%d, Species=%d, Antibiotics=%d, Figures=%d",
                audit["processed_amr"]["total_records"],
                audit["processed_amr"]["unique_species"],
                audit["processed_amr"]["unique_antibiotics"],
                len(figs))


if __name__ == "__main__":
    main()

