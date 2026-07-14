from __future__ import annotations

import numpy as np


def weighted_mae(y_true, y_pred, weights) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    weights = np.asarray(weights, dtype=float)
    denominator = np.sum(weights)
    if denominator <= 0:
        raise ValueError("WMAE denominator must be positive.")
    return float(np.sum(weights * np.abs(y_true - y_pred)) / denominator)
