"""Configuration management with YAML and environment variable overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML configuration and apply environment variable overrides."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh) or {}

    # Apply environment overrides if present
    if os.getenv("BVBRC_BASE_URL"):
        cfg.setdefault("bvbrc_api", {})["base_url"] = os.environ["BVBRC_BASE_URL"]
    if os.getenv("BVBRC_TIMEOUT"):
        cfg.setdefault("bvbrc_api", {})["timeout_seconds"] = int(os.environ["BVBRC_TIMEOUT"])
    if os.getenv("RANDOM_SEED"):
        cfg.setdefault("project", {})["random_seed"] = int(os.environ["RANDOM_SEED"])

    return cfg


def resolve_path(relative_or_abs: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (root / p)


def ensure_project_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Ensure all configured output and data directories exist."""
    paths_cfg = cfg.get("paths", {})
    resolved: Dict[str, Path] = {}
    for key, rel in paths_cfg.items():
        p = resolve_path(rel)
        p.mkdir(parents=True, exist_ok=True)
        resolved[key] = p
    return resolved

