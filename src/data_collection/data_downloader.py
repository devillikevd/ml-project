"""Resumable data downloader and local dataset loader for BV-BRC AMR data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data_collection.bvbrc_client import BVBRCClient
from src.utils.config import resolve_path
from src.utils.helpers import file_sha256, load_json, save_json, utc_now_iso

logger = logging.getLogger("amr_pipeline.data_downloader")


def load_local_dataset(path: Path | str) -> pd.DataFrame:
    """Load a local CSV, TSV, or Parquet file as an alternative input source."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Local dataset not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p, low_memory=False)
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(p, sep="\t", low_memory=False)
    if suffix == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Unsupported local file format '{suffix}'. Use CSV, TSV, or Parquet.")


def download_bvbrc_dataset(
    cfg: Dict[str, Any],
    target_amr_records: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Path]:
    """Download real BV-BRC AMR, genome, and AMR-gene datasets with resume support.

    Raw files are stored in data/raw/ without overwriting existing completed files
    unless `force=True`.
    """
    api_cfg = cfg.get("bvbrc_api", {})
    raw_dir = resolve_path(cfg["paths"]["data_raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    amr_path = raw_dir / "bvbrc_genome_amr_raw.parquet"
    genome_path = raw_dir / "bvbrc_genome_metadata_raw.parquet"
    sp_gene_path = raw_dir / "bvbrc_sp_gene_amr_raw.parquet"
    meta_path = raw_dir / "acquisition_metadata.json"
    checkpoint_path = raw_dir / ".amr_download_checkpoint.json"
    amr_chunks_dir = raw_dir / "amr_pages"
    amr_chunks_dir.mkdir(parents=True, exist_ok=True)

    target_records = int(target_amr_records or api_cfg.get("target_amr_records", 30000))
    page_size = int(api_cfg.get("page_size", 2500))
    evidence = str(api_cfg.get("amr_evidence_filter", "Laboratory Method"))

    client = BVBRCClient(
        base_url=api_cfg.get("base_url", "https://www.bv-brc.org/api"),
        user_agent=api_cfg.get("user_agent", "BVBRC-AMR-Research-Pipeline/1.0"),
        timeout=int(api_cfg.get("timeout_seconds", 30)),
        max_retries=int(api_cfg.get("max_retries", 4)),
        backoff_factor=float(api_cfg.get("backoff_factor", 1.5)),
    )

    # 1. Download genome_amr (stratified by target_species if configured, resumable)
    target_species: List[str] = api_cfg.get("target_species", [])
    if amr_path.exists() and not force:
        logger.info("Using existing raw AMR dataset: %s", amr_path)
        amr_df = pd.read_parquet(amr_path)
        total_available = None
    else:
        if force:
            for old_f in amr_chunks_dir.glob("page_*.parquet"):
                old_f.unlink()
            if checkpoint_path.exists():
                checkpoint_path.unlink()

        species_list = target_species if target_species else [None]
        per_species_target = max(1, target_records // len(species_list))
        total_available = {}

        completed_species: List[str] = []
        if checkpoint_path.exists() and not force:
            ckpt = load_json(checkpoint_path)
            completed_species = ckpt.get("completed_species", [])

        page_idx = len(list(amr_chunks_dir.glob("page_*.parquet")))
        for sp in species_list:
            sp_key = sp or "ALL"
            if sp_key in completed_species:
                continue
            offset = 0
            while offset < per_species_target:
                batch_lim = min(page_size, per_species_target - offset)
                records, content_range = client.fetch_amr_page(
                    evidence=evidence,
                    limit=batch_lim,
                    offset=offset,
                    species=sp,
                )
                if content_range and "/" in content_range:
                    total_available[sp_key] = content_range.split("/")[-1]
                if not records:
                    break

                chunk_file = amr_chunks_dir / f"page_{page_idx:04d}.parquet"
                pd.DataFrame(records).to_parquet(chunk_file, index=False)
                offset += len(records)
                page_idx += 1
                logger.info("Downloaded %d/%d AMR records for %s (Content-Range: %s)", offset, per_species_target, sp_key, content_range)
                if len(records) < batch_lim:
                    break

            completed_species.append(sp_key)
            save_json({"completed_species": completed_species}, checkpoint_path)

        chunk_files = sorted(amr_chunks_dir.glob("page_*.parquet"))
        if not chunk_files:
            raise RuntimeError("No AMR records were downloaded from BV-BRC.")
        amr_df = pd.concat([pd.read_parquet(f) for f in chunk_files], ignore_index=True)
        amr_df.to_parquet(amr_path, index=False)
        if checkpoint_path.exists():
            checkpoint_path.unlink()

    unique_genome_ids = sorted(amr_df["genome_id"].dropna().astype(str).unique().tolist())
    logger.info("Unique genome_ids in AMR sample: %d", len(unique_genome_ids))

    # 2. Download genome metadata
    if genome_path.exists() and not force:
        logger.info("Using existing raw genome metadata: %s", genome_path)
        genome_df = pd.read_parquet(genome_path)
    else:
        logger.info("Fetching genome metadata for %d unique genomes...", len(unique_genome_ids))
        genome_records = client.fetch_genomes_by_ids(
            unique_genome_ids,
            batch_size=int(api_cfg.get("genome_batch_size", 80)),
        )
        genome_df = pd.DataFrame(genome_records)
        genome_df.to_parquet(genome_path, index=False)
        logger.info("Saved %d genome metadata records to %s", len(genome_df), genome_path)

    # 3. Download sp_gene AMR annotations
    if sp_gene_path.exists() and not force:
        logger.info("Using existing raw sp_gene AMR annotations: %s", sp_gene_path)
        sp_gene_df = pd.read_parquet(sp_gene_path)
    else:
        logger.info("Fetching sp_gene AMR annotations for %d unique genomes...", len(unique_genome_ids))
        sp_records = client.fetch_amr_genes_by_genome_ids(
            unique_genome_ids,
            batch_size=int(api_cfg.get("sp_gene_batch_size", 40)),
        )
        sp_gene_df = pd.DataFrame(sp_records)
        sp_gene_df.to_parquet(sp_gene_path, index=False)
        logger.info("Saved %d sp_gene AMR records to %s", len(sp_gene_df), sp_gene_path)

    # 4. Save acquisition metadata
    acq_meta = {
        "acquired_at_utc": utc_now_iso(),
        "source": "BV-BRC Data API (https://www.bv-brc.org/api)",
        "amr_evidence_filter": evidence,
        "amr_records_downloaded": int(len(amr_df)),
        "amr_total_available_in_bvbrc": total_available,
        "unique_genomes_in_amr": int(len(unique_genome_ids)),
        "genome_metadata_records": int(len(genome_df)),
        "sp_gene_amr_records": int(len(sp_gene_df)),
        "files": {
            "amr_raw": {"path": str(amr_path), "sha256": file_sha256(amr_path)},
            "genome_raw": {"path": str(genome_path), "sha256": file_sha256(genome_path)},
            "sp_gene_raw": {"path": str(sp_gene_path), "sha256": file_sha256(sp_gene_path)},
        },
        "provenance_notes": {
            "genome_amr": "Laboratory-confirmed susceptibility phenotypes (evidence == 'Laboratory Method').",
            "genome": "BV-BRC genome assembly, taxonomy, and quality metadata.",
            "sp_gene": "Sequence-based AMR gene annotations (CARD/PATRIC/NDARO via BLAT/K-mer Search); independent of lab MIC phenotype.",
        },
    }
    save_json(acq_meta, meta_path)

    return {
        "amr_raw": amr_path,
        "genome_raw": genome_path,
        "sp_gene_raw": sp_gene_path,
        "metadata": meta_path,
    }
