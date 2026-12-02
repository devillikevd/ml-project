"""Shared utility helpers for reproducibility, hashing, and JSON I/O."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(data: Any, path: Path | str, indent: int = 2) -> Path:
    """Serialize data to JSON with UTF-8 encoding."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, default=str)
    return out


def load_json(path: Path | str) -> Any:
    """Load JSON from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)

