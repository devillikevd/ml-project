"""Leakage-safe, group-aware train/test splitting and validation utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def stratified_group_train_test_split(
    df: pd.DataFrame,
    target_col: str,
    group_col: str = "genome_id",
    n_splits: int = 5,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform a stratified, group-aware train/test split (default 80/20 via 5 folds).

    Guarantees zero overlap of `group_col` (genome_id) between train and test sets.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    y = df[target_col].to_numpy()
    groups = df[group_col].astype(str).to_numpy()

    train_idx, test_idx = next(sgkf.split(df, y, groups))

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    if overlap:
        raise AssertionError(f"Group leakage detected! {len(overlap)} overlapping groups.")

    return train_idx, test_idx

