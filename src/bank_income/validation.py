from __future__ import annotations

import numpy as np
import pandas as pd


def make_validation_mask(
    train: pd.DataFrame,
    dt_col: str = "dt",
    valid_month: str | None = None,
    valid_size: float = 0.2,
    random_seed: int = 42,
) -> np.ndarray:
    """Use the latest available month as validation; fall back to random split."""

    if dt_col in train.columns:
        dt = train[dt_col].astype(str)
        month = valid_month or sorted(dt.dropna().unique())[-1]
        mask = dt.eq(month).to_numpy()
        if 0 < mask.sum() < len(mask):
            return mask

    rng = np.random.default_rng(random_seed)
    return rng.random(len(train)) < valid_size
