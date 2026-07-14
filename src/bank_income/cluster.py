from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .calibration import hash_folds
from .metrics import weighted_mae


def build_cluster_matrix(
    x_valid: pd.DataFrame,
    x_test: pd.DataFrame,
    base_valid: np.ndarray,
    best_valid: np.ndarray,
    correction_valid: np.ndarray,
    base_test: np.ndarray,
    best_test: np.ndarray,
    correction_test: np.ndarray,
    max_features: int,
    pca_components: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    numeric_cols = x_valid.select_dtypes(include=[np.number]).columns.tolist()
    valid_num = x_valid[numeric_cols].to_numpy(dtype=np.float32, copy=True)
    test_num = x_test[numeric_cols].to_numpy(dtype=np.float32, copy=True)
    valid_num[~np.isfinite(valid_num)] = np.nan
    test_num[~np.isfinite(test_num)] = np.nan
    valid_num = signed_log1p(valid_num)
    test_num = signed_log1p(test_num)

    with np.errstate(all="ignore"):
        variances = np.nanvar(valid_num, axis=0)
    variances = np.where(np.isfinite(variances), variances, -np.inf)
    selected_idx = np.argsort(variances)[::-1][: min(max_features, len(numeric_cols))]
    selected_cols = [numeric_cols[i] for i in selected_idx]
    selected_valid = valid_num[:, selected_idx]
    selected_test = test_num[:, selected_idx]

    extras_valid = np.vstack(
        [
            np.log1p(np.clip(base_valid, 0, None)),
            np.log1p(np.clip(best_valid, 0, None)),
            signed_log1p(correction_valid),
            safe_ratio(best_valid, base_valid),
        ]
    ).T
    extras_test = np.vstack(
        [
            np.log1p(np.clip(base_test, 0, None)),
            np.log1p(np.clip(best_test, 0, None)),
            signed_log1p(correction_test),
            safe_ratio(best_test, base_test),
        ]
    ).T
    matrix_valid = np.hstack([selected_valid, extras_valid]).astype(np.float32, copy=False)
    matrix_test = np.hstack([selected_test, extras_test]).astype(np.float32, copy=False)
    imputer = SimpleImputer(strategy="median").fit(matrix_valid)
    matrix_valid = imputer.transform(matrix_valid)
    matrix_test = imputer.transform(matrix_test)
    scaler = StandardScaler().fit(matrix_valid)
    matrix_valid = scaler.transform(matrix_valid)
    matrix_test = scaler.transform(matrix_test)

    n_components = min(pca_components, matrix_valid.shape[1], matrix_valid.shape[0] - 1)
    if n_components >= 2 and matrix_valid.shape[1] > n_components:
        pca = PCA(n_components=n_components, random_state=random_seed, svd_solver="randomized").fit(matrix_valid)
        matrix_valid = pca.transform(matrix_valid)
        matrix_test = pca.transform(matrix_test)
        pca_scaler = StandardScaler().fit(matrix_valid)
        matrix_valid = pca_scaler.transform(matrix_valid)
        matrix_test = pca_scaler.transform(matrix_test)

    report = {
        "fit_scope": "first_matrix_only",
        "numeric_features_available": len(numeric_cols),
        "numeric_features_selected": len(selected_cols),
        "selected_features": selected_cols,
        "matrix_columns_after_pca": int(matrix_valid.shape[1]),
    }
    return matrix_valid, matrix_test, report


def append_prediction_features(
    matrix_valid: np.ndarray,
    matrix_test: np.ndarray,
    base_valid: np.ndarray,
    current_valid: np.ndarray,
    correction_valid: np.ndarray,
    base_test: np.ndarray,
    current_test: np.ndarray,
    correction_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    extras_valid = np.vstack(
        [
            np.log1p(np.clip(base_valid, 0, None)),
            np.log1p(np.clip(current_valid, 0, None)),
            signed_log1p(correction_valid),
            safe_ratio(current_valid, base_valid),
        ]
    ).T
    extras_test = np.vstack(
        [
            np.log1p(np.clip(base_test, 0, None)),
            np.log1p(np.clip(current_test, 0, None)),
            signed_log1p(correction_test),
            safe_ratio(current_test, base_test),
        ]
    ).T
    return np.hstack([matrix_valid, extras_valid]), np.hstack([matrix_test, extras_test])


def fit_cluster_labels(
    matrix_valid: np.ndarray,
    matrix_test: np.ndarray,
    n_clusters: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.cluster import MiniBatchKMeans

    clusterer = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_seed,
        batch_size=4096,
        n_init=8,
        max_iter=200,
        reassignment_ratio=0.01,
    )
    labels_valid = clusterer.fit_predict(matrix_valid).astype(int)
    labels_test = clusterer.predict(matrix_test).astype(int)
    return labels_valid, labels_test


def multiplier_oof(
    ids: pd.Series,
    y: np.ndarray,
    w: np.ndarray,
    base: np.ndarray,
    correction: np.ndarray,
    labels: np.ndarray,
    min_rows: int,
    shrink_rows: float,
    alpha: float,
    clip_min: float,
    clip_max: float,
    n_folds: int = 5,
) -> np.ndarray:
    folds = hash_folds(ids, n_folds)
    out = np.zeros_like(base, dtype=float)
    for fold in sorted(np.unique(folds)):
        fit = folds != fold
        valid = folds == fold
        params = fit_cluster_multiplier(
            labels[fit],
            y[fit],
            w[fit],
            base[fit],
            correction[fit],
            min_rows=min_rows,
            shrink_rows=shrink_rows,
            clip_min=clip_min,
            clip_max=clip_max,
        )
        out[valid] = apply_cluster_multiplier(
            base[valid],
            correction[valid],
            labels[valid],
            params,
            alpha=alpha,
            clip_min=clip_min,
            clip_max=clip_max,
        )
    return out


def fit_cluster_multiplier(
    labels: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    base_pred: np.ndarray,
    correction: np.ndarray,
    min_rows: int,
    shrink_rows: float,
    clip_min: float,
    clip_max: float,
) -> dict[str, Any]:
    grid = np.round(np.arange(0.0, 2.251, 0.05), 2)
    values: dict[int, float] = {}
    for label in np.unique(labels):
        mask = labels == label
        if int(mask.sum()) < min_rows:
            continue
        best_mult = 1.0
        best_score = float("inf")
        for mult in grid:
            pred = np.clip(base_pred[mask] + float(mult) * correction[mask], clip_min, clip_max)
            score = weighted_mae(y[mask], pred, weights[mask])
            if score < best_score:
                best_score = score
                best_mult = float(mult)
        shrink = float(mask.sum() / (mask.sum() + shrink_rows)) if shrink_rows > 0 else 1.0
        values[int(label)] = float(1.0 + shrink * (best_mult - 1.0))
    return {"default": 1.0, "values": values}


def apply_cluster_multiplier(
    base_pred: np.ndarray,
    correction: np.ndarray,
    labels: np.ndarray,
    params: dict[str, Any],
    alpha: float,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    raw_multiplier = values_for_labels(labels, params, default=1.0)
    multiplier = 1.0 + float(alpha) * (raw_multiplier - 1.0)
    return np.clip(base_pred + multiplier * correction, clip_min, clip_max)


def values_for_labels(labels: np.ndarray, params: dict[str, Any], default: float) -> np.ndarray:
    fallback = float(params.get("default", default))
    out = np.full(len(labels), fallback, dtype=float)
    for label, value in params.get("values", {}).items():
        out[labels == int(label)] = float(value)
    return out


def signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    denominator = np.where(np.abs(denominator) < 1e-6, np.nan, denominator)
    ratio = numerator / denominator
    ratio[~np.isfinite(ratio)] = 1.0
    return np.clip(ratio, 0.0, 3.0)
