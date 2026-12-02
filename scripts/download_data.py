"""CLI script to download real BV-BRC AMR, genome, and sp_gene datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_collection.data_downloader import download_bvbrc_dataset
from src.data_collection.data_validator import validate_raw_amr, validate_raw_genome
from src.utils.config import ensure_project_dirs, load_config, resolve_path
from src.utils.logging_config import setup_logging
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real BV-BRC AMR datasets.")
    parser.add_argument("--target-records", type=int, default=None, help="Number of AMR records to fetch.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing raw files.")
    args = parser.parse_args()

    cfg = load_config()
    ensure_project_dirs(cfg)
    log_path = resolve_path(cfg["paths"]["logs_dir"]) / "download_data.log"
    logger = setup_logging("amr_pipeline", log_file=log_path)

    logger.info("Starting BV-BRC data acquisition...")
    paths = download_bvbrc_dataset(cfg, target_amr_records=args.target_records, force=args.force)

    amr_df = pd.read_parquet(paths["amr_raw"])
    genome_df = pd.read_parquet(paths["genome_raw"])
    sp_df = pd.read_parquet(paths["sp_gene_raw"])

    amr_val = validate_raw_amr(amr_df)
    gen_val = validate_raw_genome(genome_df)
    logger.info("AMR validation passed=%s summary=%s warnings=%s", amr_val.passed, amr_val.summary, amr_val.warnings)
    logger.info("Genome validation passed=%s summary=%s warnings=%s", gen_val.passed, gen_val.summary, gen_val.warnings)
    logger.info("sp_gene AMR rows=%d, unique genomes=%d", len(sp_df), sp_df["genome_id"].nunique() if not sp_df.empty else 0)


if __name__ == "__main__":
    main()

