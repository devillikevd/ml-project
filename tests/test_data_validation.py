"""Tests for data loading and schema validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_collection.data_downloader import load_local_dataset
from src.data_collection.data_validator import (
    validate_processed_dataset,
    validate_raw_amr,
    validate_raw_genome,
)


def test_load_local_dataset_formats(tmp_path):
    # Synthetic fixture for software I/O testing only
    df = pd.DataFrame({"genome_id": ["1.1", "2.2"], "antibiotic": ["ampicillin", "ciprofloxacin"]})

    csv_p = tmp_path / "sample.csv"
    tsv_p = tmp_path / "sample.tsv"
    pq_p = tmp_path / "sample.parquet"
    df.to_csv(csv_p, index=False)
    df.to_csv(tsv_p, sep="\t", index=False)
    df.to_parquet(pq_p, index=False)

    assert len(load_local_dataset(csv_p)) == 2
    assert len(load_local_dataset(tsv_p)) == 2
    assert len(load_local_dataset(pq_p)) == 2

    with pytest.raises(ValueError):
        bad_p = tmp_path / "sample.xlsx"
        bad_p.write_text("dummy")
        load_local_dataset(bad_p)


def test_validate_raw_amr_and_genome():
    # Synthetic fixture for software validation testing only
    amr_df = pd.DataFrame(
        {
            "genome_id": ["1.1", "2.2"],
            "genome_name": ["Escherichia coli A", "Klebsiella pneumoniae B"],
            "antibiotic": ["ciprofloxacin", "ampicillin"],
            "resistant_phenotype": ["Resistant", "Susceptible"],
            "evidence": ["Laboratory Method", "Laboratory Method"],
        }
    )
    rep = validate_raw_amr(amr_df)
    assert rep.passed

    bad_amr = amr_df.drop(columns=["antibiotic"])
    assert not validate_raw_amr(bad_amr).passed

    genome_df = pd.DataFrame(
        {
            "genome_id": ["1.1", "2.2"],
            "species": ["Escherichia coli", "Klebsiella pneumoniae"],
            "genus": ["Escherichia", "Klebsiella"],
            "genome_length": [5000000, 5400000],
            "gc_content": [50.8, 57.2],
        }
    )
    assert validate_raw_genome(genome_df).passed


def test_validate_processed_dataset_rejects_invalid_phenotype_and_dups():
    df = pd.DataFrame(
        {
            "genome_id": ["1.1", "1.1"],
            "species_clean": ["Escherichia coli", "Escherichia coli"],
            "antibiotic_clean": ["ciprofloxacin", "ciprofloxacin"],
            "phenotype_code": ["R", "X"],
        }
    )
    rep = validate_processed_dataset(df)
    assert not rep.passed
    assert any("Invalid phenotype_code" in e for e in rep.errors)
    assert any("Duplicate" in e for e in rep.errors)

