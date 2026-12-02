"""Reusable BV-BRC Data API client with pagination, retries, and batch queries."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

import requests

logger = logging.getLogger("amr_pipeline.bvbrc_client")


class BVBRCClientError(RuntimeError):
    """Raised when a BV-BRC API request fails after retries."""


class BVBRCClient:
    """HTTP client for the BV-BRC Data API (https://www.bv-brc.org/api)."""

    def __init__(
        self,
        base_url: str = "https://www.bv-brc.org/api",
        user_agent: str = "BVBRC-AMR-Research-Pipeline/1.0",
        timeout: int = 30,
        max_retries: int = 4,
        backoff_factor: float = 1.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": user_agent,
            }
        )

    def _get(self, url: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Execute GET request with exponential backoff retries."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    if not isinstance(data, list):
                        raise BVBRCClientError(f"Unexpected JSON payload type from {url}: {type(data)}")
                    return data, resp.headers.get("Content-Range")
                if resp.status_code in (429, 500, 502, 503, 504):
                    logger.warning(
                        "Transient HTTP %s on %s (attempt %d/%d)",
                        resp.status_code,
                        url,
                        attempt,
                        self.max_retries,
                    )
                else:
                    raise BVBRCClientError(
                        f"BV-BRC API returned HTTP {resp.status_code} for {url}: {resp.text[:300]}"
                    )
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                logger.warning(
                    "Request error on %s (attempt %d/%d): %s",
                    url,
                    attempt,
                    self.max_retries,
                    exc,
                )

            if attempt < self.max_retries:
                sleep_s = self.backoff_factor ** attempt
                time.sleep(sleep_s)

        raise BVBRCClientError(f"Failed to fetch {url} after {self.max_retries} attempts: {last_exc}")

    @staticmethod
    def _rql_quote(value: str) -> str:
        """Encode a literal value for BV-BRC RQL queries."""
        return quote(str(value), safe="")

    def fetch_amr_page(
        self,
        evidence: str = "Laboratory Method",
        limit: int = 2500,
        offset: int = 0,
        species: Optional[str] = None,
        select_fields: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Fetch one paginated slice of genome_amr records, optionally filtered by species."""
        fields = select_fields or [
            "id",
            "genome_id",
            "genome_name",
            "taxon_id",
            "antibiotic",
            "resistant_phenotype",
            "measurement",
            "measurement_sign",
            "measurement_value",
            "measurement_unit",
            "laboratory_typing_method",
            "testing_standard",
            "testing_standard_year",
            "evidence",
            "pmid",
            "date_inserted",
            "date_modified",
        ]
        ev_q = self._rql_quote(evidence)
        select_q = ",".join(fields)
        if species:
            sp_q = self._rql_quote(species)
            filter_expr = f"and(eq(evidence,{ev_q}),eq(genome_name,{sp_q}*))"
        else:
            filter_expr = f"eq(evidence,{ev_q})"
        url = (
            f"{self.base_url}/genome_amr/"
            f"?{filter_expr}"
            f"&select({select_q})"
            f"&sort(+genome_id,+id)"
            f"&limit({limit},{offset})"
        )
        return self._get(url)

    def fetch_genomes_by_ids(
        self,
        genome_ids: Iterable[str],
        batch_size: int = 80,
        select_fields: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch genome metadata and assembly statistics for a collection of genome_ids."""
        ids = list(dict.fromkeys(str(g) for g in genome_ids if g))
        fields = select_fields or [
            "genome_id",
            "genome_name",
            "taxon_id",
            "species",
            "genus",
            "family",
            "order",
            "class",
            "phylum",
            "superkingdom",
            "genome_length",
            "gc_content",
            "contigs",
            "contig_n50",
            "contig_l50",
            "cds",
            "patric_cds",
            "refseq_cds",
            "hypothetical_cds",
            "hypothetical_cds_ratio",
            "plfam_cds_ratio",
            "checkm_completeness",
            "checkm_contamination",
            "coarse_consistency",
            "fine_consistency",
            "genome_quality",
            "isolation_country",
            "geographic_group",
            "isolation_source",
            "gram_stain",
            "completion_date",
            "bioproject_accession",
            "biosample_accession",
        ]
        select_q = ",".join(fields)
        results: List[Dict[str, Any]] = []

        total_batches = (len(ids) + batch_size - 1) // batch_size
        for batch_idx, i in enumerate(range(0, len(ids), batch_size), start=1):
            chunk = ids[i : i + batch_size]
            in_expr = ",".join(self._rql_quote(g) for g in chunk)
            url = (
                f"{self.base_url}/genome/"
                f"?in(genome_id,({in_expr}))"
                f"&select({select_q})"
                f"&limit({len(chunk) + 20})"
            )
            batch_data, _ = self._get(url)
            results.extend(batch_data)
            if batch_idx % 20 == 0 or batch_idx == total_batches:
                logger.info("Genome metadata batch %d/%d (%d records)", batch_idx, total_batches, len(results))
        return results

    def fetch_amr_genes_by_genome_ids(
        self,
        genome_ids: Iterable[str],
        batch_size: int = 40,
        page_limit: int = 5000,
    ) -> List[Dict[str, Any]]:
        """Fetch specialty_gene (sp_gene) Antibiotic Resistance annotations for genome_ids."""
        ids = list(dict.fromkeys(str(g) for g in genome_ids if g))
        fields = [
            "genome_id",
            "gene",
            "property",
            "source",
            "classification",
            "function",
            "product",
            "evidence",
            "identity",
            "query_coverage",
            "subject_coverage",
        ]
        select_q = ",".join(fields)
        prop_q = "Antibiotic*Resistance"
        results: List[Dict[str, Any]] = []

        total_batches = (len(ids) + batch_size - 1) // batch_size
        for batch_idx, i in enumerate(range(0, len(ids), batch_size), start=1):
            chunk = ids[i : i + batch_size]
            in_expr = ",".join(self._rql_quote(g) for g in chunk)
            offset = 0
            while True:
                url = (
                    f"{self.base_url}/sp_gene/"
                    f"?and(in(genome_id,({in_expr})),eq(property,{prop_q}))"
                    f"&select({select_q})"
                    f"&limit({page_limit},{offset})"
                )
                batch_data, _ = self._get(url)
                results.extend(batch_data)
                if len(batch_data) < page_limit:
                    break
                offset += page_limit
            if batch_idx % 20 == 0 or batch_idx == total_batches:
                logger.info("sp_gene AMR batch %d/%d (%d records)", batch_idx, total_batches, len(results))
        return results
