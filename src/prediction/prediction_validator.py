"""Input validation for AMR resistance prediction inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class PredictionInputResult:
    """Validation outcome for user-provided prediction inputs."""

    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_prediction_inputs(
    inputs: Dict[str, Any],
    schema: Dict[str, Any],
) -> PredictionInputResult:
    """Validate species, antibiotic, and numeric genomic ranges before inference."""
    errors: List[str] = []
    warnings: List[str] = []

    sp = inputs.get("species_clean")
    ab = inputs.get("antibiotic_clean")
    if not sp or not str(sp).strip():
        errors.append("Bacterial species is required.")
    elif schema.get("species_options") and sp not in schema["species_options"]:
        warnings.append(f"Species '{sp}' was not in primary training vocabulary; prediction relies on taxonomic/genomic generalization.")

    if not ab or not str(ab).strip():
        errors.append("Antibiotic is required.")
    elif schema.get("antibiotic_options") and ab not in schema["antibiotic_options"]:
        warnings.append(f"Antibiotic '{ab}' was not in primary training vocabulary; prediction confidence may be lower.")

    gc = inputs.get("gc_content")
    if gc is not None and not (10.0 <= float(gc) <= 90.0):
        errors.append("GC content (%) must be between 10 and 90.")

    gl = inputs.get("genome_length")
    if gl is not None and float(gl) <= 0:
        errors.append("Genome length (bp) must be positive.")

    comp = inputs.get("checkm_completeness")
    if comp is not None and not (0.0 <= float(comp) <= 100.0):
        errors.append("CheckM completeness (%) must be between 0 and 100.")

    return PredictionInputResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

