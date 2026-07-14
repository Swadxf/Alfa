from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .metrics import weighted_mae


@dataclass
class DecileCalibration:
    edges: list[float]
    global_scale: float
    global_bias: float
    bin_params: dict[str, tuple[float, float]]
    clip_min: float
    clip_max: float

    def transform(self, raw_pred: np.ndarray) -> np.ndarray:
        raw_pred = np.asarray(raw_pred, dtype=float)
        bin_ids = assign_bins(raw_pred, np.asarray(self.edges, dtype=float))
        out = np.empty_like(raw_pred, dtype=float)
        for bin_id in np.unique(bin_ids):
            scale, bias = self.bin_params.get(str(int(bin_id)), (self.global_scale, self.global_bias))
            mask = bin_ids == bin_id
            out[mask] = scale * raw_pred[mask] + bias
        return np.clip(out, self.clip_min, self.clip_max)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edges": self.edges,
            "global_scale": self.global_scale,
            "global_bias": self.global_bias,
            "bin_params": {key: [float(v[0]), float(v[1])] for key, v in self.bin_params.items()},
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
        }


def fit_decile_calibration(
    raw_pred: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_bins: int,
    min_bin_rows: int,
    clip_min: float,
    clip_max: float,
) -> DecileCalibration:
    raw_pred = np.asarray(raw_pred, dtype=float)
    edges = unique_quantile_edges(raw_pred, n_bins)
    global_scale, global_bias = fit_affine_grid(raw_pred, y, w, clip_min, clip_max)
    bin_ids = assign_bins(raw_pred, edges)
    params: dict[str, tuple[float, float]] = {}

    for bin_id in np.unique(bin_ids):
        mask = bin_ids == bin_id
        if int(mask.sum()) < min_bin_rows:
            params[str(int(bin_id))] = (global_scale, global_bias)
            continue
        scale, bias = fit_affine_grid(raw_pred[mask], y[mask], w[mask], clip_min, clip_max)
        params[str(int(bin_id))] = (scale, bias)

    return DecileCalibration(
        edges=[float(x) for x in edges],
        global_scale=float(global_scale),
        global_bias=float(global_bias),
        bin_params=params,
        clip_min=float(clip_min),
        clip_max=float(clip_max),
    )


def two_fold_decile_oof(
    ids: pd.Series,
    raw_pred: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_bins: int,
    min_bin_rows: int,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    folds = hash_folds(ids, 2)
    oof = np.zeros(len(raw_pred), dtype=float)
    for fold in sorted(np.unique(folds)):
        fit = folds != fold
        valid = folds == fold
        calibrator = fit_decile_calibration(
            raw_pred[fit],
            y[fit],
            w[fit],
            n_bins=n_bins,
            min_bin_rows=max(100, min_bin_rows // 2),
            clip_min=clip_min,
            clip_max=clip_max,
        )
        oof[valid] = calibrator.transform(raw_pred[valid])
    return oof


def fit_2d_bin_bias(
    advanced_pred: np.ndarray,
    delta: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    pred_bins: int,
    delta_bins: int,
    min_rows: int,
    shrink_rows: float,
) -> dict[str, Any]:
    pred_edges = unique_quantile_edges(advanced_pred, pred_bins)
    delta_edges = unique_quantile_edges(delta, delta_bins)
    pred_ids = assign_bins(advanced_pred, pred_edges)
    delta_ids = assign_bins(delta, delta_edges)
    global_bias = weighted_median(y - advanced_pred, w)
    values: dict[str, float] = {}

    for pred_id in np.unique(pred_ids):
        for delta_id in np.unique(delta_ids):
            mask = (pred_ids == pred_id) & (delta_ids == delta_id)
            if int(mask.sum()) < min_rows:
                continue
            local = weighted_median(y[mask] - advanced_pred[mask], w[mask])
            shrink = float(mask.sum() / (mask.sum() + shrink_rows)) if shrink_rows > 0 else 1.0
            values[f"{int(pred_id)}:{int(delta_id)}"] = float(global_bias + shrink * (local - global_bias))

    return {
        "pred_edges": [float(x) for x in pred_edges],
        "delta_edges": [float(x) for x in delta_edges],
        "default": float(global_bias),
        "values": values,
    }


def apply_2d_bin_bias(
    advanced_pred: np.ndarray,
    delta: np.ndarray,
    params: dict[str, Any],
    alpha: float,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    pred_edges = np.asarray(params["pred_edges"], dtype=float)
    delta_edges = np.asarray(params["delta_edges"], dtype=float)
    pred_ids = assign_bins(advanced_pred, pred_edges)
    delta_ids = assign_bins(delta, delta_edges)
    bias = np.full(len(advanced_pred), float(params["default"]), dtype=float)
    for key, value in params["values"].items():
        pred_id, delta_id = (int(part) for part in key.split(":"))
        bias[(pred_ids == pred_id) & (delta_ids == delta_id)] = float(value)
    return np.clip(advanced_pred + float(alpha) * bias, clip_min, clip_max)


def two_dimensional_bias_oof(
    ids: pd.Series,
    residual_pred: np.ndarray,
    advanced_pred: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    pred_bins: int,
    delta_bins: int,
    min_rows: int,
    shrink_rows: float,
    alpha: float,
    clip_min: float,
    clip_max: float,
    n_folds: int = 5,
) -> np.ndarray:
    folds = hash_folds(ids, n_folds)
    delta = advanced_pred - residual_pred
    oof = np.zeros(len(advanced_pred), dtype=float)
    for fold in sorted(np.unique(folds)):
        fit = folds != fold
        valid = folds == fold
        params = fit_2d_bin_bias(
            advanced_pred[fit],
            delta[fit],
            y[fit],
            w[fit],
            pred_bins=pred_bins,
            delta_bins=delta_bins,
            min_rows=min_rows,
            shrink_rows=shrink_rows,
        )
        oof[valid] = apply_2d_bin_bias(
            advanced_pred[valid],
            delta[valid],
            params,
            alpha=alpha,
            clip_min=clip_min,
            clip_max=clip_max,
        )
    return oof


def fit_affine_grid(
    pred: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    clip_min: float,
    clip_max: float,
) -> tuple[float, float]:
    best_score = float("inf")
    best_scale = 1.0
    best_bias = 0.0
    for scale in np.linspace(0.75, 1.50, 76):
        scaled = pred * float(scale)
        for bias in np.linspace(-60_000, 60_000, 61):
            candidate = np.clip(scaled + float(bias), clip_min, clip_max)
            score = weighted_mae(y, candidate, w)
            if score < best_score:
                best_score = score
                best_scale = float(scale)
                best_bias = float(bias)

    for scale in np.linspace(max(0.2, best_scale - 0.08), best_scale + 0.08, 33):
        scaled = pred * float(scale)
        for bias in np.linspace(best_bias - 8_000, best_bias + 8_000, 33):
            candidate = np.clip(scaled + float(bias), clip_min, clip_max)
            score = weighted_mae(y, candidate, w)
            if score < best_score:
                best_score = score
                best_scale = float(scale)
                best_bias = float(bias)
    return best_scale, best_bias


def unique_quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    unique = np.unique(edges)
    if len(unique) < 3:
        return np.asarray([-np.inf, np.inf], dtype=float)
    return unique.astype(float)


def assign_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges[1:-1], values, side="right"), 0, len(edges) - 2)


def hash_folds(ids: pd.Series, n_folds: int) -> np.ndarray:
    hashed = pd.util.hash_pandas_object(ids.astype(str), index=False).to_numpy(dtype=np.uint64)
    return (hashed % n_folds).astype(int)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return 0.0
    values = values[mask]
    weights = weights[mask]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cutoff = 0.5 * float(weights.sum())
    idx = int(np.searchsorted(np.cumsum(weights), cutoff, side="left"))
    return float(values[min(idx, len(values) - 1)])


def build_submission(
    sample_submission: pd.DataFrame,
    test_raw: pd.DataFrame,
    predictions: np.ndarray,
    config: PipelineConfig,
) -> pd.DataFrame:
    pred_by_id = pd.Series(predictions, index=test_raw[config.id_col].astype(str))
    result = sample_submission.copy()
    result[config.prediction_col] = result[config.id_col].astype(str).map(pred_by_id)
    if result[config.prediction_col].isna().any():
        raise ValueError("Some sample_submission ids were not found in test predictions.")
    return result
