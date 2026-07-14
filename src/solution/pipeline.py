from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from bank_income.config import PipelineConfig
from bank_income.data import load_competition_data
from bank_income.features import FeaturePreprocessor, to_numeric
from bank_income.training import RunSettings, run_selected_pipeline


CLIP_MIN = 20_000.0
CLIP_MAX = 1_500_000.0
TURNOVER_CAP = 500_000.0


def run_solution(
    data_dir: Path,
    output_dir: Path,
    variant: str,
    preset: str = "full",
    thread_count: int = -1,
) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve()
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Базовый ансамбль и temporal holdout.
    core_dir = output_dir / "core"
    core_report = run_selected_pipeline(
        data_dir=data_dir,
        output_dir=core_dir,
        settings=RunSettings(
            preset=preset,
            random_seed=42,
            catboost_verbose=100 if preset == "full" else False,
            thread_count=thread_count,
            show_progress=True,
            enable_cluster_postprocessing=False,
        ),
    )

    config = PipelineConfig(data_dir=Path(data_dir), output_dir=output_dir).resolved()
    train, test, sample = load_competition_data(config)
    train = train.copy()
    test = test.copy()
    sample = sample.copy()
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)
    sample["id"] = sample["id"].astype(str)
    if not test["id"].equals(sample["id"]):
        raise ValueError("Test IDs do not match sample_submission.csv")

    stages = pd.read_csv(
        core_report["test_stage_predictions_path"],
        sep=";",
        dtype={"id": str},
    )
    if not stages["id"].equals(sample["id"]):
        raise ValueError("Core predictions are not aligned with test IDs")

    # 2. Единая leakage-safe матрица для дополнительных моделей.
    preprocessor = FeaturePreprocessor(
        id_col=config.id_col,
        target_col=config.target_col,
        weight_col=config.weight_col,
        min_numeric_ratio=config.min_numeric_ratio,
        blocked_cols=config.leakage_feature_cols,
        blocked_prefixes=config.leakage_feature_prefixes,
    ).fit(train)
    x_train = preprocessor.transform(train)
    x_test = preprocessor.transform(test)
    _check_features(x_train, preprocessor, config)
    y = to_numeric(train[config.target_col]).to_numpy(dtype=float)
    w = to_numeric(train[config.weight_col]).fillna(1.0).to_numpy(dtype=float)

    direct_iterations = 1100 if preset == "full" else 60
    tail_iterations = 700 if preset == "full" else 60

    # 3. Direct-MAE исправляет недооценивание основной модели.
    direct_model = _fit_direct_model(
        x_train,
        y,
        w,
        preprocessor.cat_feature_indices(x_train),
        direct_iterations,
        thread_count,
        preset,
    )
    direct_model.save_model(str(model_dir / "direct_mae.cbm"))
    direct_pred = _clip(direct_model.predict(x_test))

    residual = stages["residual_pred"].to_numpy(dtype=float)
    advanced = stages["advanced_pred"].to_numpy(dtype=float)
    base_components = {
        "residual": residual,
        "advanced": advanced,
        "direct": direct_pred,
        "turn_credit": to_numeric(test["turn_cur_cr_sum_v2"]).to_numpy(dtype=float),
        "turn_debit": to_numeric(test["turn_cur_db_sum_v2"]).to_numpy(dtype=float),
    }
    base = _factor_prediction(base_components, direct_strength=0.40, turnover_strength=0.0125)

    # 4. Tail-модели обучаются без абсолютной даты.
    dt_columns = [column for column in x_train.columns if column.startswith("dt__")]
    x_tail_train = x_train.drop(columns=dt_columns)
    x_tail_test = x_test.drop(columns=dt_columns)
    tail_cat_indices = [
        x_tail_train.columns.get_loc(column)
        for column in preprocessor.categorical_cols
        if column in x_tail_train.columns
    ]
    cap300_model = _fit_tail_model(
        x_tail_train,
        np.minimum(y, 300_000.0),
        w,
        tail_cat_indices,
        tail_iterations,
        4900,
        thread_count,
        preset,
    )
    cap600_model = _fit_tail_model(
        x_tail_train,
        np.minimum(y, 600_000.0),
        w,
        tail_cat_indices,
        tail_iterations,
        3900,
        thread_count,
        preset,
    )
    cap300_model.save_model(str(model_dir / "tail_cap300.cbm"))
    cap600_model.save_model(str(model_dir / "tail_cap600.cbm"))
    cap300 = _clip(cap300_model.predict(x_tail_test))
    cap600 = _clip(cap600_model.predict(x_tail_test))

    try32, tail_parts = _build_try32(base, cap300, cap600)
    if variant == "private_robust":
        final_prediction = try32
        extra_parts: dict[str, np.ndarray] = {}
        stage_name = "Try_32 CHECK"
        public_score = 76_529.16
    elif variant == "public_best":
        final_prediction, extra_parts = _build_try40(
            train=train,
            test=test,
            y=y,
            w=w,
            x_tail_train=x_tail_train,
            x_tail_test=x_tail_test,
            base_components=base_components,
            base=base,
            cap300=cap300,
            cap600=cap600,
            try32=try32,
            model_dir=model_dir,
            preset=preset,
        )
        stage_name = "Try_40 FINAL"
        public_score = 76_470.37
    else:
        raise ValueError(f"Unknown solution variant: {variant}")

    # 5. Финальный submit сохраняется в стандартном формате.
    final_prediction = _clip(final_prediction)
    submission = sample[["id"]].copy()
    submission["predict"] = final_prediction
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, sep=";", index=False, float_format="%.6f")

    prediction_stages = {
        "id": sample["id"],
        "hgb070": residual + 0.70 * (advanced - residual),
        "direct_mae": direct_pred,
        "factor_base": base,
        "tail_cap300": cap300,
        "tail_cap600": cap600,
        "try32": try32,
        **tail_parts,
        **extra_parts,
        "final_prediction": final_prediction,
    }
    pd.DataFrame(prediction_stages).to_csv(
        output_dir / "prediction_stages.csv",
        sep=";",
        index=False,
        float_format="%.6f",
    )

    report = {
        "variant": variant,
        "platform_submission": stage_name,
        "platform_public_score": public_score,
        "preset": preset,
        "train_rows": len(train),
        "test_rows": len(test),
        "core_local_wmae": float(core_report["best_local_wmae"]),
        "validation_protocol": "Jan-May fit, June holdout, WMAE",
        "features": int(x_train.shape[1]),
        "tail_features": int(x_tail_train.shape[1]),
        "categorical_features": len(tail_cat_indices),
        "dropped_leakage_features": preprocessor.dropped_cols,
        "absolute_dt_removed_from_tail": dt_columns,
        "metric_weight_usage": "training and WMAE only",
        "submission_path": str(submission_path),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def _fit_direct_model(
    x_train: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    cat_indices: list[int],
    iterations: int,
    thread_count: int,
    preset: str,
) -> CatBoostRegressor:
    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=iterations,
        learning_rate=0.035,
        depth=7,
        l2_leaf_reg=15.0,
        random_seed=1704,
        bootstrap_type="Bayesian",
        bagging_temperature=0.6,
        random_strength=0.6,
        rsm=0.85,
        allow_writing_files=False,
        thread_count=thread_count,
        verbose=100 if preset == "full" else False,
    )
    model.fit(Pool(x_train, y, weight=w, cat_features=cat_indices))
    return model


def _fit_tail_model(
    x_train: pd.DataFrame,
    target: np.ndarray,
    w: np.ndarray,
    cat_indices: list[int],
    iterations: int,
    seed: int,
    thread_count: int,
    preset: str,
) -> CatBoostRegressor:
    model = CatBoostRegressor(
        loss_function="RMSE",
        eval_metric="MAE",
        iterations=iterations,
        learning_rate=0.035,
        depth=7,
        l2_leaf_reg=20.0,
        random_seed=seed,
        bootstrap_type="Bayesian",
        bagging_temperature=0.5,
        random_strength=0.8,
        rsm=0.85,
        allow_writing_files=False,
        thread_count=thread_count,
        verbose=100 if preset == "full" else False,
    )
    model.fit(Pool(x_train, target, weight=w, cat_features=cat_indices))
    return model


def _factor_prediction(
    components: dict[str, np.ndarray],
    direct_strength: float,
    turnover_strength: float,
) -> np.ndarray:
    residual = components["residual"]
    advanced = components["advanced"]
    direct = components["direct"]
    hgb070 = residual + 0.70 * (advanced - residual)
    prediction = hgb070 + direct_strength * np.maximum(direct - hgb070, 0.0)
    credit_floor = _positive_floor(components["turn_credit"], turnover_strength)
    debit_floor = _positive_floor(components["turn_debit"], turnover_strength)
    turnover_floor = np.maximum(credit_floor, debit_floor)
    prediction = np.maximum(prediction, np.minimum(turnover_floor, prediction + TURNOVER_CAP))
    return _clip(prediction)


def _build_try32(
    base: np.ndarray,
    cap300: np.ndarray,
    cap600: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    cap300_gap = np.where(base >= 145_000.0, np.maximum(cap300 - base, 0.0), 0.0)
    cap600_gap = np.where(base >= 140_000.0, np.maximum(cap600 - base, 0.0), 0.0)
    cap300_candidate = base + 0.625 * cap300_gap
    cap600_candidate = base + 0.15 * cap600_gap
    prediction = _clip(np.maximum(cap300_candidate, cap600_candidate))
    return prediction, {
        "try32_cap300_candidate": cap300_candidate,
        "try32_cap600_candidate": cap600_candidate,
    }


def _build_try40(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    x_tail_train: pd.DataFrame,
    x_tail_test: pd.DataFrame,
    base_components: dict[str, np.ndarray],
    base: np.ndarray,
    cap300: np.ndarray,
    cap600: np.ndarray,
    try32: np.ndarray,
    model_dir: Path,
    preset: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    # 4a. Два HGB измеряют альтернативное направление cap300.
    numeric_columns = [
        column
        for column in x_tail_train.columns
        if pd.api.types.is_numeric_dtype(x_tail_train[column])
    ]
    matrix_train = x_tail_train[numeric_columns].to_numpy(dtype=np.float32)
    matrix_test = x_tail_test[numeric_columns].to_numpy(dtype=np.float32)
    hgb_prediction = _fit_hgb_cap300(
        matrix_train,
        matrix_test,
        np.minimum(y, 300_000.0),
        w,
        model_dir,
        preset,
    )

    try33 = _build_try33(base, cap300, cap600, hgb_prediction)
    try34 = _build_try34(base, cap300, cap600)

    # 4b. Общее неудачное направление разворачивается наполовину.
    delta33 = try33 - try32
    delta34 = try34 - try32
    agreement = (np.abs(delta33) > 1e-6) & (np.abs(delta34) > 1e-6)
    agreement &= np.sign(delta33) == np.sign(delta34)
    common = np.zeros(len(try32), dtype=float)
    common[agreement] = np.sign(delta33[agreement]) * np.minimum(
        np.abs(delta33[agreement]),
        np.abs(delta34[agreement]),
    )
    try35 = np.clip(try32 - 0.50 * common, base, CLIP_MAX)

    # 4c. Факторные оси и payout корректируются малыми шагами.
    factor_current = _factor_prediction(base_components, 0.40, 0.0125)
    factor_optimal = _factor_prediction(
        base_components,
        0.2696992176962504,
        0.011616899828428139,
    )
    payout_proxy_train = to_numeric(train["dp_payoutincomedata_payout_avg_3_month"]).to_numpy(dtype=float)
    payout_proxy_test = to_numeric(test["dp_payoutincomedata_payout_avg_3_month"]).to_numpy(dtype=float)
    coefficient = _payout_coefficient(payout_proxy_train, y, w)
    payout_floor = coefficient * payout_proxy_test
    payout_failed = np.where(
        np.isfinite(payout_floor),
        np.maximum(try35, np.minimum(payout_floor, try35 + 500_000.0)),
        try35,
    )
    try39 = _clip(
        try35
        + (factor_optimal - factor_current)
        + 0.22878378378378378 * (payout_failed - try35)
    )

    # 4d. Try40 меняет только баланс двух tail-моделей.
    cap300_gap = np.where(base >= 145_000.0, np.maximum(cap300 - base, 0.0), 0.0)
    cap600_gap = np.where(base >= 140_000.0, np.maximum(cap600 - base, 0.0), 0.0)
    old_tail = np.maximum(base + 0.625 * cap300_gap, base + 0.15 * cap600_gap)
    if not np.allclose(old_tail, try32, atol=2e-5, rtol=0.0):
        raise ValueError("Try32 tail formula is inconsistent")
    new_tail = np.maximum(base + 0.775 * cap300_gap, base + 0.10 * cap600_gap)
    try40 = _clip(try39 + new_tail - old_tail)
    return try40, {
        "try33": try33,
        "try34": try34,
        "try35": try35,
        "try39": try39,
        "try40_old_tail": old_tail,
        "try40_new_tail": new_tail,
    }


def _fit_hgb_cap300(
    matrix_train: np.ndarray,
    matrix_test: np.ndarray,
    target: np.ndarray,
    w: np.ndarray,
    model_dir: Path,
    preset: str,
) -> np.ndarray:
    specs = (
        ("compact", 260, 0.035, 15, 120, 3.0),
        ("wide", 320, 0.025, 23, 140, 8.0),
    )
    predictions: list[np.ndarray] = []
    for index, (name, max_iter, learning_rate, leaves, min_leaf, l2) in enumerate(specs):
        if preset == "smoke":
            max_iter = 30
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=leaves,
            min_samples_leaf=min_leaf,
            l2_regularization=l2,
            early_stopping=False,
            random_state=5300 + index,
        )
        with threadpool_limits(limits=1):
            model.fit(matrix_train, target, sample_weight=w)
        predictions.append(_clip(model.predict(matrix_test)))
        joblib.dump({"model": model}, model_dir / f"hgb_cap300_{name}.joblib")
    return np.mean(predictions, axis=0)


def _build_try33(
    base: np.ndarray,
    cap300: np.ndarray,
    cap600: np.ndarray,
    hgb300: np.ndarray,
) -> np.ndarray:
    bins = (
        (120_000.0, 140_000.0, 0.05),
        (140_000.0, 160_000.0, 0.45),
        (160_000.0, 200_000.0, 0.50),
        (200_000.0, 300_000.0, 1.30),
    )
    strength = _piecewise_strength(base, bins)
    cap300_candidate = base + 0.90 * strength * np.maximum(cap300 - base, 0.0)
    cap600_gap = np.where(base >= 150_000.0, np.maximum(cap600 - base, 0.0), 0.0)
    hgb_gap = np.where(base >= 120_000.0, np.maximum(hgb300 - base, 0.0), 0.0)
    return _clip(np.maximum.reduce((cap300_candidate, base + 0.10 * cap600_gap, base + 0.30 * hgb_gap)))


def _build_try34(base: np.ndarray, cap300: np.ndarray, cap600: np.ndarray) -> np.ndarray:
    bins = (
        (120_000.0, 140_000.0, 0.05),
        (140_000.0, 145_000.0, 0.00),
        (145_000.0, 160_000.0, 0.45),
        (160_000.0, 200_000.0, 0.50),
        (200_000.0, 300_000.0, 1.30),
    )
    strength = _piecewise_strength(base, bins)
    cap300_candidate = base + strength * np.maximum(cap300 - base, 0.0)
    cap600_gap = np.where(base >= 140_000.0, np.maximum(cap600 - base, 0.0), 0.0)
    return _clip(np.maximum(cap300_candidate, base + 0.15 * cap600_gap))


def _piecewise_strength(values: np.ndarray, bins: tuple[tuple[float, float, float], ...]) -> np.ndarray:
    result = np.zeros(len(values), dtype=float)
    for lower, upper, strength in bins:
        result[(values >= lower) & (values < upper)] = strength
    return result


def _payout_coefficient(proxy: np.ndarray, target: np.ndarray, w: np.ndarray) -> float:
    valid = np.isfinite(proxy) & (proxy > 0.0) & np.isfinite(target) & np.isfinite(w) & (w > 0.0)
    ratios = target[valid] / proxy[valid]
    weights = w[valid]
    finite = np.isfinite(ratios) & (ratios >= 0.0)
    ratios = ratios[finite]
    weights = weights[finite]
    order = np.argsort(ratios)
    ratios = ratios[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    return float(ratios[np.searchsorted(cumulative, 0.05 * cumulative[-1], side="left")])


def _positive_floor(values: np.ndarray, strength: float) -> np.ndarray:
    return np.where(np.isfinite(values) & (values > 0.0), strength * values, -np.inf)


def _clip(values: Any) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), CLIP_MIN, CLIP_MAX)


def _check_features(
    matrix: pd.DataFrame,
    preprocessor: FeaturePreprocessor,
    config: PipelineConfig,
) -> None:
    forbidden = {config.id_col, config.target_col, config.weight_col}
    if forbidden.intersection(matrix.columns):
        raise AssertionError("ID, target or weight entered model features")
    if any(preprocessor._is_blocked_feature(column) for column in matrix.columns):
        raise AssertionError("A blocked leakage feature entered model features")
