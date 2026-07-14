from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd

from .calibration import (
    apply_2d_bin_bias,
    build_submission,
    fit_2d_bin_bias,
    fit_decile_calibration,
    hash_folds,
    two_dimensional_bias_oof,
    two_fold_decile_oof,
)
from .cluster import (
    append_prediction_features,
    apply_cluster_multiplier,
    build_cluster_matrix,
    fit_cluster_labels,
    fit_cluster_multiplier,
    multiplier_oof,
)
from .config import PipelineConfig
from .data import load_competition_data
from .features import FeaturePreprocessor, to_numeric
from .metrics import weighted_mae
from .validation import make_validation_mask

try:
    from progress_utils import log, progress_iter
except Exception:  # pragma: no cover - used only in stripped environments.
    def log(message: str) -> None:
        print(message)

    def progress_iter(iterable, desc: str | None = None, unit: str = "it", leave: bool = True, disable: bool = False):
        del desc, unit, leave, disable
        yield from iterable


@dataclass(frozen=True)
class QuantileSpec:
    name: str
    alpha: float
    weight: float
    seed: int
    validation_iterations: int
    final_iterations: int


@dataclass(frozen=True)
class ResidualSpec:
    name: str
    weight: float
    seed: int
    iterations: int
    depth: int


@dataclass(frozen=True)
class RunSettings:
    preset: str = "full"
    valid_month: str | None = None
    random_seed: int = 42
    catboost_verbose: int | bool = 200
    thread_count: int = -1
    show_progress: bool = True
    enable_cluster_postprocessing: bool = False


QUANTILE_SPECS = [
    QuantileSpec("q70", alpha=0.70, weight=0.40, seed=404, validation_iterations=1400, final_iterations=1387),
    QuantileSpec("q65", alpha=0.65, weight=0.25, seed=303, validation_iterations=1400, final_iterations=1400),
    QuantileSpec("q75", alpha=0.75, weight=0.25, seed=505, validation_iterations=1400, final_iterations=1397),
    QuantileSpec("q80", alpha=0.80, weight=0.10, seed=606, validation_iterations=1400, final_iterations=1400),
]

RESIDUAL_SPECS = [
    ResidualSpec("tail_residual_1800d2_seed783", weight=0.764, seed=783, iterations=1800, depth=2),
    ResidualSpec("tail_residual_1200d3_seed777", weight=-0.441, seed=777, iterations=1200, depth=3),
]

HGB_COMPACT_PARAMS = {
    "max_iter": 240,
    "learning_rate": 0.035,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 120,
    "l2_regularization": 1.0,
}

HGB_WIDE_PARAMS = {
    "max_iter": 280,
    "learning_rate": 0.024,
    "max_leaf_nodes": 21,
    "min_samples_leaf": 140,
    "l2_regularization": 3.0,
}


def run_selected_pipeline(data_dir: Path, output_dir: Path, settings: RunSettings) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    (output_dir / "oof").mkdir(exist_ok=True)
    (output_dir / "reports").mkdir(exist_ok=True)

    config = PipelineConfig(
        data_dir=Path(data_dir),
        output_dir=output_dir,
        valid_month=settings.valid_month,
        random_seed=settings.random_seed,
    ).resolved()

    log("Loading raw CSV files")
    train_raw, test_raw, sample_submission = load_competition_data(config)
    y_all = to_numeric(train_raw[config.target_col]).astype(float).to_numpy()
    w_all = to_numeric(train_raw[config.weight_col]).fillna(1.0).astype(float).to_numpy()
    valid_mask = make_validation_mask(
        train_raw,
        valid_month=config.valid_month,
        random_seed=config.random_seed,
        valid_size=config.valid_size,
    )
    train_mask = ~valid_mask
    ids_valid = train_raw.loc[valid_mask, config.id_col].astype(str).reset_index(drop=True)
    y_valid = y_all[valid_mask]
    w_valid = w_all[valid_mask]

    log(f"Train rows: {int(train_mask.sum())}, validation rows: {int(valid_mask.sum())}, test rows: {len(test_raw)}")
    preprocessor = FeaturePreprocessor(
        id_col=config.id_col,
        target_col=config.target_col,
        weight_col=config.weight_col,
        min_numeric_ratio=config.min_numeric_ratio,
        blocked_cols=config.leakage_feature_cols,
        blocked_prefixes=config.leakage_feature_prefixes,
    ).fit(train_raw.loc[train_mask].reset_index(drop=True))
    x_train = preprocessor.transform(train_raw)
    x_test = preprocessor.transform(test_raw)
    x_fit = x_train.loc[train_mask].reset_index(drop=True)
    x_valid = x_train.loc[valid_mask].reset_index(drop=True)
    x_all = x_train.reset_index(drop=True)
    ids_fit = train_raw.loc[train_mask, config.id_col].astype(str).reset_index(drop=True)
    y_fit = y_all[train_mask]
    w_fit = w_all[train_mask]
    cat_indices = preprocessor.cat_feature_indices(x_train)
    if preprocessor.dropped_cols:
        log("Dropped leakage-prone features: " + ", ".join(preprocessor.dropped_cols))

    stage_rows: list[dict[str, Any]] = []
    reports: dict[str, Any] = {
        "preset": settings.preset,
        "data_dir": str(config.data_dir),
        "output_dir": str(output_dir),
        "validation_rows": int(valid_mask.sum()),
        "train_rows": int(train_mask.sum()),
        "test_rows": int(len(test_raw)),
        "feature_preprocessing": {
            "fit_scope": "outer_train_only",
            "used_test_for_type_inference": False,
            "dropped_leakage_features": preprocessor.dropped_cols,
            "numeric_cols": len(preprocessor.numeric_cols),
            "date_cols": len(preprocessor.date_cols),
            "categorical_cols": len(preprocessor.categorical_cols),
        },
        "quantile_specs": [spec.__dict__ for spec in QUANTILE_SPECS],
        "residual_specs": [spec.__dict__ for spec in RESIDUAL_SPECS],
        "cluster_postprocessing_enabled": settings.enable_cluster_postprocessing,
    }

    raw_fit, raw_valid, raw_all, raw_test, quantile_report = train_quantile_blend(
        x_train=x_train,
        x_test=x_test,
        y_all=y_all,
        w_all=w_all,
        train_mask=train_mask,
        valid_mask=valid_mask,
        cat_indices=cat_indices,
        output_dir=output_dir,
        settings=settings,
    )
    reports["quantile"] = quantile_report
    add_stage(stage_rows, "raw_quantile_blend", y_valid, raw_valid, w_valid)

    base_calibrator = fit_decile_calibration(
        raw_fit,
        y_fit,
        w_fit,
        n_bins=10,
        min_bin_rows=300,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    base_fit = base_calibrator.transform(raw_fit)
    base_valid = base_calibrator.transform(raw_valid)
    full_base_calibrator = fit_decile_calibration(
        raw_all,
        y_all,
        w_all,
        n_bins=10,
        min_bin_rows=300,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    base_all = full_base_calibrator.transform(raw_all)
    base_test = full_base_calibrator.transform(raw_test)
    reports["base_calibration"] = {
        "validation_fit_scope": "outer_train_only",
        "submission_fit_scope": "all_train_only",
        "validation_calibrator": base_calibrator.to_dict(),
        "submission_calibrator": full_base_calibrator.to_dict(),
    }
    add_stage(stage_rows, "quantile_blend_decile_base", y_valid, base_valid, w_valid)

    residual_fit, residual_valid, residual_all, residual_test, residual_report = train_residual_ensemble_no_leak(
        x_fit=x_fit,
        x_valid=x_valid,
        x_all=x_all,
        x_test=x_test,
        ids_fit=ids_fit,
        y_fit=y_fit,
        w_fit=w_fit,
        y_all=y_all,
        w_all=w_all,
        y_valid=y_valid,
        w_valid=w_valid,
        base_fit=base_fit,
        base_valid=base_valid,
        base_all=base_all,
        base_test=base_test,
        cat_indices=cat_indices,
        config=config,
        output_dir=output_dir,
        settings=settings,
    )
    reports["residual"] = residual_report
    add_stage(stage_rows, "residual_catboost_ensemble", y_valid, residual_valid, w_valid)

    advanced_fit, advanced_valid, advanced_all, advanced_test, advanced_report = apply_advanced_hgb_correction_no_leak(
        x_fit=x_fit,
        x_valid=x_valid,
        x_all=x_all,
        x_test=x_test,
        y_fit=y_fit,
        w_fit=w_fit,
        y_all=y_all,
        w_all=w_all,
        base_fit=base_fit,
        current_fit=residual_fit,
        base_valid=base_valid,
        current_valid=residual_valid,
        base_all=base_all,
        current_all=residual_all,
        base_test=base_test,
        current_test=residual_test,
        config=config,
        settings=settings,
    )
    reports["advanced_hgb"] = advanced_report
    add_stage(stage_rows, "advanced_hgb_blend", y_valid, advanced_valid, w_valid)

    stable_fit, stable_valid, stable_all, stable_test, stable_report = apply_stable_2d_calibration_no_leak(
        residual_fit=residual_fit,
        advanced_fit=advanced_fit,
        residual_valid=residual_valid,
        advanced_valid=advanced_valid,
        residual_all=residual_all,
        advanced_all=advanced_all,
        residual_test=residual_test,
        advanced_test=advanced_test,
        y_fit=y_fit,
        w_fit=w_fit,
        y_all=y_all,
        w_all=w_all,
        config=config,
    )
    reports["stable_2d_calibration"] = stable_report
    add_stage(stage_rows, "stable_2d_calibration", y_valid, stable_valid, w_valid)

    cluster_test_predictions: dict[str, np.ndarray] = {}
    if settings.enable_cluster_postprocessing:
        fine_fit, fine_valid, fine_all, fine_test, fine_report = apply_cluster_multiplier_stage_no_leak(
            stage_name="cluster_multiplier_k30",
            x_fit=x_fit,
            x_valid=x_valid,
            x_all=x_all,
            x_test=x_test,
            y_fit=y_fit,
            w_fit=w_fit,
            y_all=y_all,
            w_all=w_all,
            base_fit=base_fit,
            base_valid=base_valid,
            base_all=base_all,
            current_valid=stable_valid,
            current_fit=stable_fit,
            current_all=stable_all,
            base_test=base_test,
            current_test=stable_test,
            n_clusters=30,
            label_seed=4096 + 30,
            matrix_seed=4096,
            max_features=180,
            pca_components=56,
            min_rows=100,
            shrink_rows=50.0,
            alpha=1.0,
            config=config,
        )
        reports["cluster_multiplier_k30"] = fine_report
        add_stage(stage_rows, "cluster_multiplier_k30", y_valid, fine_valid, w_valid)

        final_fit, final_valid, final_all, final_test, final_cluster_report = apply_cluster_multiplier_stage_no_leak(
            stage_name="cluster_multiplier_k34_stage2",
            x_fit=x_fit,
            x_valid=x_valid,
            x_all=x_all,
            x_test=x_test,
            y_fit=y_fit,
            w_fit=w_fit,
            y_all=y_all,
            w_all=w_all,
            base_fit=base_fit,
            base_valid=base_valid,
            base_all=base_all,
            current_fit=fine_fit,
            current_valid=fine_valid,
            current_all=fine_all,
            base_test=base_test,
            current_test=fine_test,
            n_clusters=34,
            label_seed=8192 + 137 + 34,
            matrix_seed=8192,
            max_features=200,
            pca_components=64,
            min_rows=220,
            shrink_rows=0.0,
            alpha=0.35,
            config=config,
        )
        reports["cluster_multiplier_k34_stage2"] = final_cluster_report
        cluster_test_predictions = {
            "cluster_k30_pred": fine_test,
            "cluster_k34_pred": final_test,
        }
        final_stage_name = "final_selected_pipeline_with_clusters"
    else:
        final_fit, final_valid, final_all, final_test = stable_fit, stable_valid, stable_all, stable_test
        reports["cluster_postprocessing"] = {
            "enabled": False,
            "reason": "Disabled by default to reduce train-specific postprocessing and improve transfer stability.",
        }
        final_stage_name = "final_selected_pipeline_no_clusters"
    add_stage(stage_rows, final_stage_name, y_valid, final_valid, w_valid)

    oof_data: dict[str, Any] = {
        "id": ids_valid,
        "target": y_valid,
        "w": w_valid,
        "base_pred": base_valid,
        "residual_pred": residual_valid,
        "advanced_pred": advanced_valid,
        "stable_2d_pred": stable_valid,
        "final_pred": final_valid,
    }
    if settings.enable_cluster_postprocessing:
        oof_data["cluster_k30_pred"] = fine_valid
        oof_data["cluster_k34_pred"] = final_valid
    oof = pd.DataFrame(oof_data)
    oof_path = output_dir / "oof" / "selected_pipeline_oof.csv"
    oof.to_csv(oof_path, sep=config.separator, index=False)

    submission = build_submission(sample_submission, test_raw, final_test, config)
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, sep=config.separator, index=False, float_format="%.6f")

    test_stage_predictions = pd.DataFrame(
        {
            "id": test_raw[config.id_col].astype(str).reset_index(drop=True),
            "base_pred": base_test,
            "residual_pred": residual_test,
            "advanced_pred": advanced_test,
            "stable_2d_pred": stable_test,
            **cluster_test_predictions,
            "final_pred": final_test,
        }
    )
    test_stage_predictions_path = output_dir / "reports" / "test_stage_predictions.csv"
    test_stage_predictions.to_csv(test_stage_predictions_path, sep=config.separator, index=False)

    stage_scores = pd.DataFrame(stage_rows)
    stage_scores_path = output_dir / "reports" / "stage_scores.csv"
    stage_scores.to_csv(stage_scores_path, sep=config.separator, index=False)

    reports.update(
        {
            "stage_scores": stage_rows,
            "best_local_wmae": float(stage_rows[-1]["wmae"]),
            "validation_protocol": "outer_holdout_no_validation_target_fit",
            "expected_reliable_wmae": None,
            "expected_reliable_range": None,
            "expected_range_passed": None,
            "submission_path": str(submission_path),
            "oof_path": str(oof_path),
            "stage_scores_path": str(stage_scores_path),
            "test_stage_predictions_path": str(test_stage_predictions_path),
            "test_prediction_min": float(np.min(final_test)),
            "test_prediction_max": float(np.max(final_test)),
            "test_prediction_mean": float(np.mean(final_test)),
        }
    )
    report_path = output_dir / "reports" / "training_report.json"
    report_path.write_text(json.dumps(to_jsonable(reports), ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(output_dir / "README_RUN.md", reports)
    log(f"Final local WMAE: {stage_rows[-1]['wmae']:.6f}")
    log(f"Submission saved to: {submission_path}")
    return reports


def train_quantile_blend(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_all: np.ndarray,
    w_all: np.ndarray,
    train_mask: np.ndarray,
    valid_mask: np.ndarray,
    cat_indices: list[int],
    output_dir: Path,
    settings: RunSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    fit_pred = np.zeros(int(train_mask.sum()), dtype=float)
    valid_pred = np.zeros(int(valid_mask.sum()), dtype=float)
    all_train_pred = np.zeros(len(x_train), dtype=float)
    test_pred = np.zeros(len(x_test), dtype=float)
    rows: list[dict[str, Any]] = []

    iterator = progress_iter(
        QUANTILE_SPECS,
        desc="Quantile CatBoost models",
        unit="model",
        disable=not settings.show_progress,
    )
    for spec in iterator:
        validation_iterations = scaled_iterations(spec.validation_iterations, settings.preset)
        final_iterations = scaled_iterations(spec.final_iterations, settings.preset)
        validation_model = fit_quantile_model(
            x_fit=x_train.loc[train_mask],
            y_fit=y_all[train_mask],
            w_fit=w_all[train_mask],
            cat_indices=cat_indices,
            spec=spec,
            iterations=validation_iterations,
            settings=settings,
            eval_data=None,
        )
        pred_fit_part = np.asarray(validation_model.predict(x_train.loc[train_mask]), dtype=float)
        pred_valid_part = np.asarray(validation_model.predict(x_train.loc[valid_mask]), dtype=float)
        fit_pred += spec.weight * pred_fit_part
        valid_pred += spec.weight * pred_valid_part
        validation_model_path = output_dir / "models" / f"quantile_validation_{spec.name}.cbm"
        validation_model.save_model(str(validation_model_path))

        final_model = fit_quantile_model(
            x_fit=x_train,
            y_fit=y_all,
            w_fit=w_all,
            cat_indices=cat_indices,
            spec=spec,
            iterations=final_iterations,
            settings=settings,
            eval_data=None,
        )
        pred_all_part = np.asarray(final_model.predict(x_train), dtype=float)
        pred_test_part = np.asarray(final_model.predict(x_test), dtype=float)
        all_train_pred += spec.weight * pred_all_part
        test_pred += spec.weight * pred_test_part
        final_model_path = output_dir / "models" / f"quantile_final_{spec.name}.cbm"
        final_model.save_model(str(final_model_path))

        rows.append(
            {
                "name": spec.name,
                "alpha": spec.alpha,
                "weight": spec.weight,
                "seed": spec.seed,
                "validation_iterations": validation_iterations,
                "final_iterations": final_iterations,
                "validation_model": str(validation_model_path),
                "final_model": str(final_model_path),
            }
        )

    return fit_pred, valid_pred, all_train_pred, test_pred, {
        "models": rows,
        "blend_weights_sum": float(sum(s.weight for s in QUANTILE_SPECS)),
        "fit_prediction_scope": "outer_train_models_predict_outer_train",
        "validation_prediction_scope": "outer_train_models_predict_outer_validation",
        "submission_prediction_scope": "all_train_models_predict_test",
    }


def fit_quantile_model(
    x_fit: pd.DataFrame,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    cat_indices: list[int],
    spec: QuantileSpec,
    iterations: int,
    settings: RunSettings,
    eval_data: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None,
):
    from catboost import CatBoostRegressor, Pool

    params = {
        "loss_function": f"Quantile:alpha={spec.alpha}",
        "eval_metric": "MAE",
        "iterations": int(iterations),
        "learning_rate": 0.04,
        "depth": 8,
        "l2_leaf_reg": 8.0,
        "random_seed": spec.seed,
        "od_type": "Iter",
        "od_wait": max(10, min(250, int(iterations // 3) if iterations > 30 else 10)),
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.5,
        "random_strength": 1.0,
        "allow_writing_files": False,
        "thread_count": settings.thread_count,
        "verbose": settings.catboost_verbose,
    }
    model = CatBoostRegressor(**params)
    fit_pool = Pool(x_fit, y_fit, weight=w_fit, cat_features=cat_indices)
    if eval_data is None:
        model.fit(fit_pool)
    else:
        x_eval, y_eval, w_eval = eval_data
        eval_pool = Pool(x_eval, y_eval, weight=w_eval, cat_features=cat_indices)
        model.fit(fit_pool, eval_set=eval_pool, use_best_model=True)
    return model


def train_residual_ensemble_no_leak(
    x_fit: pd.DataFrame,
    x_valid: pd.DataFrame,
    x_all: pd.DataFrame,
    x_test: pd.DataFrame,
    ids_fit: pd.Series,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    y_valid: np.ndarray,
    w_valid: np.ndarray,
    base_fit: np.ndarray,
    base_valid: np.ndarray,
    base_all: np.ndarray,
    base_test: np.ndarray,
    cat_indices: list[int],
    config: PipelineConfig,
    output_dir: Path,
    settings: RunSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    correction_fit = np.zeros(len(x_fit), dtype=float)
    correction_valid = np.zeros(len(x_valid), dtype=float)
    correction_all = np.zeros(len(x_all), dtype=float)
    correction_test = np.zeros(len(x_test), dtype=float)
    rows: list[dict[str, Any]] = []
    residual_fit_frame = pd.DataFrame({"id": ids_fit, "target": y_fit, "w": w_fit, "base_pred": base_fit})

    iterator = progress_iter(
        RESIDUAL_SPECS,
        desc="Residual CatBoost models",
        unit="model",
        disable=not settings.show_progress,
    )
    for spec in iterator:
        iterations = scaled_iterations(spec.iterations, settings.preset)
        validation_model = fit_residual_model(
            x_fit=x_fit,
            residual_target=y_fit - base_fit,
            weights=w_fit,
            base_fit=base_fit,
            cat_indices=cat_indices,
            spec=spec,
            iterations=iterations,
            random_seed=spec.seed,
            settings=settings,
        )
        raw_fit = np.asarray(validation_model.predict(x_fit), dtype=float)
        raw_valid = np.asarray(validation_model.predict(x_valid), dtype=float)

        final_model = fit_residual_model(
            x_fit=x_all,
            residual_target=y_all - base_all,
            weights=w_all,
            base_fit=base_all,
            cat_indices=cat_indices,
            spec=spec,
            iterations=iterations,
            random_seed=spec.seed + 100,
            settings=settings,
        )
        raw_all = np.asarray(final_model.predict(x_all), dtype=float)
        raw_test = np.asarray(final_model.predict(x_test), dtype=float)
        model_path = output_dir / "models" / f"{spec.name}_final_no_leak.cbm"
        final_model.save_model(str(model_path))

        correction_fit += spec.weight * raw_fit
        correction_valid += spec.weight * raw_valid
        correction_all += spec.weight * raw_all
        correction_test += spec.weight * raw_test
        residual_fit_frame[f"{spec.name}_raw_residual"] = raw_fit
        rows.append(
            {
                "name": spec.name,
                "weight": spec.weight,
                "iterations": iterations,
                "depth": spec.depth,
                "seed": spec.seed,
                "fit_scope": "outer_train_for_validation_all_train_for_submission",
                "model_path": str(model_path),
                "fit_wmae": float(weighted_mae(y_fit, np.clip(base_fit + raw_fit, config.clip_min, config.clip_max), w_fit)),
                "validation_wmae": float(weighted_mae(y_valid, np.clip(base_valid + raw_valid, config.clip_min, config.clip_max), w_valid)),
            }
        )

    residual_fit = np.clip(base_fit + correction_fit, config.clip_min, config.clip_max)
    residual_valid = np.clip(base_valid + correction_valid, config.clip_min, config.clip_max)
    residual_all = np.clip(base_all + correction_all, config.clip_min, config.clip_max)
    residual_test = np.clip(base_test + correction_test, config.clip_min, config.clip_max)
    residual_fit_frame["residual_correction"] = correction_fit
    residual_fit_frame["residual_ensemble_pred"] = residual_fit
    residual_fit_path = output_dir / "oof" / "residual_fit_predictions.csv"
    residual_fit_frame.to_csv(residual_fit_path, sep=config.separator, index=False)
    return residual_fit, residual_valid, residual_all, residual_test, {
        "models": rows,
        "fit_predictions_path": str(residual_fit_path),
        "validation_fit_scope": "outer_train_only",
        "submission_fit_scope": "all_train_only",
    }


def train_residual_ensemble(
    x_valid: pd.DataFrame,
    x_test: pd.DataFrame,
    ids_valid: pd.Series,
    y_valid: np.ndarray,
    w_valid: np.ndarray,
    base_valid_oof: np.ndarray,
    base_valid_fit: np.ndarray,
    base_test: np.ndarray,
    cat_indices: list[int],
    config: PipelineConfig,
    output_dir: Path,
    settings: RunSettings,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    correction_oof = np.zeros(len(x_valid), dtype=float)
    correction_test = np.zeros(len(x_test), dtype=float)
    rows: list[dict[str, Any]] = []
    residual_oof_frame = pd.DataFrame({"id": ids_valid, "target": y_valid, "w": w_valid, "base_pred": base_valid_oof})

    iterator = progress_iter(
        RESIDUAL_SPECS,
        desc="Residual CatBoost models",
        unit="model",
        disable=not settings.show_progress,
    )
    for spec in iterator:
        iterations = scaled_iterations(spec.iterations, settings.preset)
        raw_oof = residual_two_fold_oof(
            x_valid=x_valid,
            ids_valid=ids_valid,
            y_valid=y_valid,
            w_valid=w_valid,
            base_valid=base_valid_oof,
            cat_indices=cat_indices,
            spec=spec,
            iterations=iterations,
            settings=settings,
        )
        model = fit_residual_model(
            x_fit=x_valid,
            residual_target=y_valid - base_valid_fit,
            weights=w_valid,
            base_fit=base_valid_fit,
            cat_indices=cat_indices,
            spec=spec,
            iterations=iterations,
            random_seed=spec.seed + 100,
            settings=settings,
        )
        raw_test = np.asarray(model.predict(x_test), dtype=float)
        model_path = output_dir / "models" / f"{spec.name}.cbm"
        model.save_model(str(model_path))
        correction_oof += spec.weight * raw_oof
        correction_test += spec.weight * raw_test
        residual_oof_frame[f"{spec.name}_raw_residual"] = raw_oof
        rows.append(
            {
                "name": spec.name,
                "weight": spec.weight,
                "iterations": iterations,
                "depth": spec.depth,
                "seed": spec.seed,
                "model_path": str(model_path),
                "raw_residual_wmae": float(weighted_mae(y_valid, np.clip(base_valid_oof + raw_oof, config.clip_min, config.clip_max), w_valid)),
            }
        )

    residual_valid = np.clip(base_valid_oof + correction_oof, config.clip_min, config.clip_max)
    residual_test = np.clip(base_test + correction_test, config.clip_min, config.clip_max)
    residual_oof_frame["residual_correction"] = correction_oof
    residual_oof_frame["residual_ensemble_pred"] = residual_valid
    residual_oof_path = output_dir / "oof" / "residual_oof.csv"
    residual_oof_frame.to_csv(residual_oof_path, sep=config.separator, index=False)
    return residual_valid, residual_test, {"models": rows, "oof_path": str(residual_oof_path)}


def residual_two_fold_oof(
    x_valid: pd.DataFrame,
    ids_valid: pd.Series,
    y_valid: np.ndarray,
    w_valid: np.ndarray,
    base_valid: np.ndarray,
    cat_indices: list[int],
    spec: ResidualSpec,
    iterations: int,
    settings: RunSettings,
) -> np.ndarray:
    folds = hash_folds(ids_valid, 2)
    out = np.zeros(len(x_valid), dtype=float)
    for fold in sorted(np.unique(folds)):
        fit = folds != fold
        valid = folds == fold
        model = fit_residual_model(
            x_fit=x_valid.loc[fit],
            residual_target=y_valid[fit] - base_valid[fit],
            weights=w_valid[fit],
            base_fit=base_valid[fit],
            cat_indices=cat_indices,
            spec=spec,
            iterations=iterations,
            random_seed=spec.seed + int(fold),
            settings=settings,
        )
        out[valid] = np.asarray(model.predict(x_valid.loc[valid]), dtype=float)
    return out


def fit_residual_model(
    x_fit: pd.DataFrame,
    residual_target: np.ndarray,
    weights: np.ndarray,
    base_fit: np.ndarray,
    cat_indices: list[int],
    spec: ResidualSpec,
    iterations: int,
    random_seed: int,
    settings: RunSettings,
):
    from catboost import CatBoostRegressor, Pool

    tail_weight = 1.0 + 1.5 * (base_fit >= np.quantile(base_fit, 0.75)) + 1.0 * (residual_target > 0)
    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=int(iterations),
        learning_rate=0.04,
        depth=spec.depth,
        l2_leaf_reg=12.0,
        random_seed=random_seed,
        bootstrap_type="Bayesian",
        bagging_temperature=0.3,
        random_strength=1.5,
        allow_writing_files=False,
        thread_count=settings.thread_count,
        verbose=settings.catboost_verbose,
    )
    model.fit(Pool(x_fit, residual_target, weight=weights * tail_weight, cat_features=cat_indices))
    return model


def hgb_bias_fit_predict(
    matrix_fit: np.ndarray,
    target_residual: np.ndarray,
    weights: np.ndarray,
    matrices_to_predict: list[np.ndarray],
    params: dict[str, Any],
    random_seed: int,
) -> list[np.ndarray]:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    model = HistGradientBoostingRegressor(loss="absolute_error", random_state=random_seed, **params)
    with threadpool_limits(limits=1):
        model.fit(matrix_fit, target_residual, sample_weight=weights)
    return [np.asarray(model.predict(matrix), dtype=float) for matrix in matrices_to_predict]


def apply_advanced_hgb_correction_no_leak(
    x_fit: pd.DataFrame,
    x_valid: pd.DataFrame,
    x_all: pd.DataFrame,
    x_test: pd.DataFrame,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    base_fit: np.ndarray,
    current_fit: np.ndarray,
    base_valid: np.ndarray,
    current_valid: np.ndarray,
    base_all: np.ndarray,
    current_all: np.ndarray,
    base_test: np.ndarray,
    current_test: np.ndarray,
    config: PipelineConfig,
    settings: RunSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    correction_fit = current_fit - base_fit
    correction_valid = current_valid - base_valid
    matrix_fit, matrix_valid, local_feature_report = build_cluster_matrix(
        x_valid=x_fit,
        x_test=x_valid,
        base_valid=base_fit,
        best_valid=current_fit,
        correction_valid=correction_fit,
        base_test=base_valid,
        best_test=current_valid,
        correction_test=correction_valid,
        max_features=180,
        pca_components=48,
        random_seed=4040,
    )
    local_feature_report["fit_scope"] = "outer_train_only"
    model_matrix_fit, model_matrix_valid = append_prediction_features(
        matrix_fit,
        matrix_valid,
        base_fit,
        current_fit,
        correction_fit,
        base_valid,
        current_valid,
        correction_valid,
    )

    correction_all = current_all - base_all
    correction_test = current_test - base_test
    matrix_all, matrix_test, final_feature_report = build_cluster_matrix(
        x_valid=x_all,
        x_test=x_test,
        base_valid=base_all,
        best_valid=current_all,
        correction_valid=correction_all,
        base_test=base_test,
        best_test=current_test,
        correction_test=correction_test,
        max_features=180,
        pca_components=48,
        random_seed=4040,
    )
    final_feature_report["fit_scope"] = "all_train_only"
    model_matrix_all, model_matrix_test = append_prediction_features(
        matrix_all,
        matrix_test,
        base_all,
        current_all,
        correction_all,
        base_test,
        current_test,
        correction_test,
    )

    compact_params = scaled_hgb_params(HGB_COMPACT_PARAMS, settings.preset)
    wide_params = scaled_hgb_params(HGB_WIDE_PARAMS, settings.preset)
    compact_seed = 4040 + stable_seed_offset("hgb_bias_compact")
    wide_seed = 4040 + stable_seed_offset("hgb_bias_wide")
    compact_fit_bias, compact_valid_bias = hgb_bias_fit_predict(
        model_matrix_fit,
        y_fit - current_fit,
        w_fit,
        [model_matrix_fit, model_matrix_valid],
        compact_params,
        compact_seed,
    )
    wide_fit_bias, wide_valid_bias = hgb_bias_fit_predict(
        model_matrix_fit,
        y_fit - current_fit,
        w_fit,
        [model_matrix_fit, model_matrix_valid],
        wide_params,
        wide_seed,
    )
    compact_fit = np.clip(current_fit + 1.7 * compact_fit_bias, config.clip_min, config.clip_max)
    compact_valid = np.clip(current_valid + 1.7 * compact_valid_bias, config.clip_min, config.clip_max)
    wide_fit = np.clip(current_fit + 2.3 * wide_fit_bias, config.clip_min, config.clip_max)
    wide_valid = np.clip(current_valid + 2.3 * wide_valid_bias, config.clip_min, config.clip_max)
    advanced_fit = np.clip(0.5 * compact_fit + 0.5 * wide_fit, config.clip_min, config.clip_max)
    advanced_valid = np.clip(0.5 * compact_valid + 0.5 * wide_valid, config.clip_min, config.clip_max)

    compact_all_bias, compact_test_bias = hgb_bias_fit_predict(
        model_matrix_all,
        y_all - current_all,
        w_all,
        [model_matrix_all, model_matrix_test],
        compact_params,
        compact_seed,
    )
    wide_all_bias, wide_test_bias = hgb_bias_fit_predict(
        model_matrix_all,
        y_all - current_all,
        w_all,
        [model_matrix_all, model_matrix_test],
        wide_params,
        wide_seed,
    )
    compact_all = np.clip(current_all + 1.7 * compact_all_bias, config.clip_min, config.clip_max)
    compact_test = np.clip(current_test + 1.7 * compact_test_bias, config.clip_min, config.clip_max)
    wide_all = np.clip(current_all + 2.3 * wide_all_bias, config.clip_min, config.clip_max)
    wide_test = np.clip(current_test + 2.3 * wide_test_bias, config.clip_min, config.clip_max)
    advanced_all = np.clip(0.5 * compact_all + 0.5 * wide_all, config.clip_min, config.clip_max)
    advanced_test = np.clip(0.5 * compact_test + 0.5 * wide_test, config.clip_min, config.clip_max)

    report = {
        "strategy": "0.5 * hgb_bias_compact_a1.7 + 0.5 * hgb_bias_wide_a2.3",
        "validation_fit_scope": "outer_train_only",
        "submission_fit_scope": "all_train_only",
        "compact_params": compact_params,
        "wide_params": wide_params,
        "compact_seed": compact_seed,
        "wide_seed": wide_seed,
        "local_feature_report": local_feature_report,
        "final_feature_report": final_feature_report,
    }
    return advanced_fit, advanced_valid, advanced_all, advanced_test, report


def apply_advanced_hgb_correction(
    x_valid: pd.DataFrame,
    x_test: pd.DataFrame,
    ids_valid: pd.Series,
    y_valid: np.ndarray,
    w_valid: np.ndarray,
    base_valid: np.ndarray,
    current_valid: np.ndarray,
    base_test: np.ndarray,
    current_test: np.ndarray,
    config: PipelineConfig,
    settings: RunSettings,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    correction_valid = current_valid - base_valid
    correction_test = current_test - base_test
    matrix_valid, matrix_test, feature_report = build_cluster_matrix(
        x_valid=x_valid,
        x_test=x_test,
        base_valid=base_valid,
        best_valid=current_valid,
        correction_valid=correction_valid,
        base_test=base_test,
        best_test=current_test,
        correction_test=correction_test,
        max_features=180,
        pca_components=48,
        random_seed=4040,
    )
    model_matrix_valid, model_matrix_test = append_prediction_features(
        matrix_valid,
        matrix_test,
        base_valid,
        current_valid,
        correction_valid,
        base_test,
        current_test,
        correction_test,
    )

    compact_params = scaled_hgb_params(HGB_COMPACT_PARAMS, settings.preset)
    wide_params = scaled_hgb_params(HGB_WIDE_PARAMS, settings.preset)
    compact_seed = 4040 + stable_seed_offset("hgb_bias_compact")
    wide_seed = 4040 + stable_seed_offset("hgb_bias_wide")
    compact_oof = hgb_bias_oof(model_matrix_valid, y_valid - current_valid, w_valid, ids_valid, compact_params, compact_seed)
    wide_oof = hgb_bias_oof(model_matrix_valid, y_valid - current_valid, w_valid, ids_valid, wide_params, wide_seed)
    compact_valid = np.clip(current_valid + 1.7 * compact_oof, config.clip_min, config.clip_max)
    wide_valid = np.clip(current_valid + 2.3 * wide_oof, config.clip_min, config.clip_max)
    advanced_valid = np.clip(0.5 * compact_valid + 0.5 * wide_valid, config.clip_min, config.clip_max)

    compact_test_bias = hgb_bias_full(model_matrix_valid, y_valid - current_valid, w_valid, model_matrix_test, compact_params, compact_seed)
    wide_test_bias = hgb_bias_full(model_matrix_valid, y_valid - current_valid, w_valid, model_matrix_test, wide_params, wide_seed)
    compact_test = np.clip(current_test + 1.7 * compact_test_bias, config.clip_min, config.clip_max)
    wide_test = np.clip(current_test + 2.3 * wide_test_bias, config.clip_min, config.clip_max)
    advanced_test = np.clip(0.5 * compact_test + 0.5 * wide_test, config.clip_min, config.clip_max)

    report = {
        "strategy": "0.5 * hgb_bias_compact_a1.7 + 0.5 * hgb_bias_wide_a2.3",
        "compact_params": compact_params,
        "wide_params": wide_params,
        "compact_seed": compact_seed,
        "wide_seed": wide_seed,
        "feature_report": feature_report,
    }
    return advanced_valid, advanced_test, report


def hgb_bias_oof(
    matrix: np.ndarray,
    target_residual: np.ndarray,
    weights: np.ndarray,
    ids: pd.Series,
    params: dict[str, Any],
    random_seed: int,
) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    folds = hash_folds(ids, 5)
    out = np.zeros(len(matrix), dtype=float)
    for fold in sorted(np.unique(folds)):
        fit = folds != fold
        valid = folds == fold
        model = HistGradientBoostingRegressor(loss="absolute_error", random_state=random_seed + int(fold), **params)
        with threadpool_limits(limits=1):
            model.fit(matrix[fit], target_residual[fit], sample_weight=weights[fit])
        out[valid] = np.asarray(model.predict(matrix[valid]), dtype=float)
    return out


def hgb_bias_full(
    matrix_fit: np.ndarray,
    target_residual: np.ndarray,
    weights: np.ndarray,
    matrix_test: np.ndarray,
    params: dict[str, Any],
    random_seed: int,
) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    model = HistGradientBoostingRegressor(loss="absolute_error", random_state=random_seed, **params)
    with threadpool_limits(limits=1):
        model.fit(matrix_fit, target_residual, sample_weight=weights)
    return np.asarray(model.predict(matrix_test), dtype=float)


def apply_stable_2d_calibration_no_leak(
    residual_fit: np.ndarray,
    advanced_fit: np.ndarray,
    residual_valid: np.ndarray,
    advanced_valid: np.ndarray,
    residual_all: np.ndarray,
    advanced_all: np.ndarray,
    residual_test: np.ndarray,
    advanced_test: np.ndarray,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    params = {
        "pred_bins": 11,
        "delta_bins": 4,
        "min_rows": 40,
        "shrink_rows": 500.0,
        "alpha": 0.75,
    }
    local_params = fit_2d_bin_bias(
        advanced_fit,
        advanced_fit - residual_fit,
        y_fit,
        w_fit,
        pred_bins=params["pred_bins"],
        delta_bins=params["delta_bins"],
        min_rows=params["min_rows"],
        shrink_rows=params["shrink_rows"],
    )
    stable_fit = apply_2d_bin_bias(
        advanced_fit,
        advanced_fit - residual_fit,
        local_params,
        alpha=params["alpha"],
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    stable_valid = apply_2d_bin_bias(
        advanced_valid,
        advanced_valid - residual_valid,
        local_params,
        alpha=params["alpha"],
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )

    final_params = fit_2d_bin_bias(
        advanced_all,
        advanced_all - residual_all,
        y_all,
        w_all,
        pred_bins=params["pred_bins"],
        delta_bins=params["delta_bins"],
        min_rows=params["min_rows"],
        shrink_rows=params["shrink_rows"],
    )
    stable_all = apply_2d_bin_bias(
        advanced_all,
        advanced_all - residual_all,
        final_params,
        alpha=params["alpha"],
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    stable_test = apply_2d_bin_bias(
        advanced_test,
        advanced_test - residual_test,
        final_params,
        alpha=params["alpha"],
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    return stable_fit, stable_valid, stable_all, stable_test, {
        "params": params,
        "validation_fit_scope": "outer_train_only",
        "submission_fit_scope": "all_train_only",
        "validation_fitted_params": local_params,
        "submission_fitted_params": final_params,
    }


def apply_cluster_multiplier_stage_no_leak(
    stage_name: str,
    x_fit: pd.DataFrame,
    x_valid: pd.DataFrame,
    x_all: pd.DataFrame,
    x_test: pd.DataFrame,
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    base_fit: np.ndarray,
    base_valid: np.ndarray,
    base_all: np.ndarray,
    current_fit: np.ndarray,
    current_valid: np.ndarray,
    current_all: np.ndarray,
    base_test: np.ndarray,
    current_test: np.ndarray,
    n_clusters: int,
    label_seed: int,
    matrix_seed: int,
    max_features: int,
    pca_components: int,
    min_rows: int,
    shrink_rows: float,
    alpha: float,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    correction_fit = current_fit - base_fit
    correction_valid = current_valid - base_valid
    matrix_fit, matrix_valid, local_feature_report = build_cluster_matrix(
        x_valid=x_fit,
        x_test=x_valid,
        base_valid=base_fit,
        best_valid=current_fit,
        correction_valid=correction_fit,
        base_test=base_valid,
        best_test=current_valid,
        correction_test=correction_valid,
        max_features=max_features,
        pca_components=pca_components,
        random_seed=matrix_seed,
    )
    local_feature_report["fit_scope"] = "outer_train_only"
    labels_fit, labels_valid = fit_cluster_labels(matrix_fit, matrix_valid, n_clusters=n_clusters, random_seed=label_seed)
    local_params = fit_cluster_multiplier(
        labels_fit,
        y_fit,
        w_fit,
        base_fit,
        correction_fit,
        min_rows=min_rows,
        shrink_rows=shrink_rows,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    fit_pred = apply_cluster_multiplier(
        base_fit,
        correction_fit,
        labels_fit,
        local_params,
        alpha=alpha,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    valid_pred = apply_cluster_multiplier(
        base_valid,
        correction_valid,
        labels_valid,
        local_params,
        alpha=alpha,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )

    correction_all = current_all - base_all
    correction_test = current_test - base_test
    matrix_all, matrix_test, final_feature_report = build_cluster_matrix(
        x_valid=x_all,
        x_test=x_test,
        base_valid=base_all,
        best_valid=current_all,
        correction_valid=correction_all,
        base_test=base_test,
        best_test=current_test,
        correction_test=correction_test,
        max_features=max_features,
        pca_components=pca_components,
        random_seed=matrix_seed,
    )
    final_feature_report["fit_scope"] = "all_train_only"
    labels_all, labels_test = fit_cluster_labels(matrix_all, matrix_test, n_clusters=n_clusters, random_seed=label_seed)
    final_params = fit_cluster_multiplier(
        labels_all,
        y_all,
        w_all,
        base_all,
        correction_all,
        min_rows=min_rows,
        shrink_rows=shrink_rows,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    all_pred = apply_cluster_multiplier(
        base_all,
        correction_all,
        labels_all,
        final_params,
        alpha=alpha,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    test_pred = apply_cluster_multiplier(
        base_test,
        correction_test,
        labels_test,
        final_params,
        alpha=alpha,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    report = {
        "stage_name": stage_name,
        "validation_fit_scope": "outer_train_only",
        "submission_fit_scope": "all_train_only",
        "n_clusters": n_clusters,
        "label_seed": label_seed,
        "matrix_seed": matrix_seed,
        "max_features": max_features,
        "pca_components": pca_components,
        "min_rows": min_rows,
        "shrink_rows": shrink_rows,
        "alpha": alpha,
        "local_feature_report": local_feature_report,
        "final_feature_report": final_feature_report,
        "validation_cluster_params": to_jsonable(local_params),
        "submission_cluster_params": to_jsonable(final_params),
    }
    return fit_pred, valid_pred, all_pred, test_pred, report


def apply_stable_2d_calibration(
    ids_valid: pd.Series,
    residual_valid: np.ndarray,
    advanced_valid: np.ndarray,
    residual_test: np.ndarray,
    advanced_test: np.ndarray,
    y_valid: np.ndarray,
    w_valid: np.ndarray,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    params = {
        "pred_bins": 11,
        "delta_bins": 4,
        "min_rows": 40,
        "shrink_rows": 500.0,
        "alpha": 0.75,
    }
    stable_valid = two_dimensional_bias_oof(
        ids=ids_valid,
        residual_pred=residual_valid,
        advanced_pred=advanced_valid,
        y=y_valid,
        w=w_valid,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
        **params,
    )
    full_params = fit_2d_bin_bias(
        advanced_valid,
        advanced_valid - residual_valid,
        y_valid,
        w_valid,
        pred_bins=params["pred_bins"],
        delta_bins=params["delta_bins"],
        min_rows=params["min_rows"],
        shrink_rows=params["shrink_rows"],
    )
    stable_test = apply_2d_bin_bias(
        advanced_test,
        advanced_test - residual_test,
        full_params,
        alpha=params["alpha"],
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    return stable_valid, stable_test, {"params": params, "fitted_params": full_params}


def apply_cluster_multiplier_stage(
    stage_name: str,
    x_valid: pd.DataFrame,
    x_test: pd.DataFrame,
    ids_valid: pd.Series,
    y_valid: np.ndarray,
    w_valid: np.ndarray,
    base_valid: np.ndarray,
    current_valid: np.ndarray,
    base_test: np.ndarray,
    current_test: np.ndarray,
    n_clusters: int,
    label_seed: int,
    matrix_seed: int,
    max_features: int,
    pca_components: int,
    min_rows: int,
    shrink_rows: float,
    alpha: float,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    correction_valid = current_valid - base_valid
    correction_test = current_test - base_test
    matrix_valid, matrix_test, feature_report = build_cluster_matrix(
        x_valid=x_valid,
        x_test=x_test,
        base_valid=base_valid,
        best_valid=current_valid,
        correction_valid=correction_valid,
        base_test=base_test,
        best_test=current_test,
        correction_test=correction_test,
        max_features=max_features,
        pca_components=pca_components,
        random_seed=matrix_seed,
    )
    labels_valid, labels_test = fit_cluster_labels(matrix_valid, matrix_test, n_clusters=n_clusters, random_seed=label_seed)
    oof_pred = multiplier_oof(
        ids=ids_valid,
        y=y_valid,
        w=w_valid,
        base=base_valid,
        correction=correction_valid,
        labels=labels_valid,
        min_rows=min_rows,
        shrink_rows=shrink_rows,
        alpha=alpha,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
        n_folds=5,
    )
    full_params = fit_cluster_multiplier(
        labels_valid,
        y_valid,
        w_valid,
        base_valid,
        correction_valid,
        min_rows=min_rows,
        shrink_rows=shrink_rows,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    test_pred = apply_cluster_multiplier(
        base_test,
        correction_test,
        labels_test,
        full_params,
        alpha=alpha,
        clip_min=config.clip_min,
        clip_max=config.clip_max,
    )
    report = {
        "stage_name": stage_name,
        "n_clusters": n_clusters,
        "label_seed": label_seed,
        "matrix_seed": matrix_seed,
        "max_features": max_features,
        "pca_components": pca_components,
        "min_rows": min_rows,
        "shrink_rows": shrink_rows,
        "alpha": alpha,
        "feature_report": feature_report,
        "cluster_params": to_jsonable(full_params),
    }
    return oof_pred, test_pred, report


def add_stage(rows: list[dict[str, Any]], name: str, y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> None:
    rows.append({"stage": name, "wmae": float(weighted_mae(y, pred, w))})
    log(f"{name}: WMAE={rows[-1]['wmae']:.6f}")


def scaled_iterations(iterations: int, preset: str) -> int:
    if preset == "smoke":
        return max(12, min(40, int(round(iterations * 0.025))))
    return int(iterations)


def scaled_hgb_params(params: dict[str, Any], preset: str) -> dict[str, Any]:
    out = dict(params)
    if preset == "smoke":
        out["max_iter"] = min(int(out["max_iter"]), 30)
    return out


def stable_seed_offset(text: str) -> int:
    return sum((idx + 1) * ord(char) for idx, char in enumerate(text)) % 10_000


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_summary(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Alfa Practice Selected Full Training Run",
        "",
        f"Preset: `{report['preset']}`",
        f"Best local WMAE: `{float(report['best_local_wmae']):.6f}`",
        f"Submission: `{report['submission_path']}`",
        f"OOF: `{report['oof_path']}`",
        "",
        "## Stage Scores",
        "",
        "| stage | wmae |",
        "| --- | --- |",
    ]
    for row in report["stage_scores"]:
        lines.append(f"| {row['stage']} | {float(row['wmae']):.6f} |")
    lines.extend(
        [
            "",
            "## Selected Pipeline",
            "",
            "1. Quantile CatBoost blend: q70/q65/q75/q80 with weights 0.40/0.25/0.25/0.10.",
            "2. Train-fitted decile calibration.",
            "3. Residual CatBoost ensemble with the two stable residual models.",
            "4. HGB local correction blend from the best advanced approach.",
            "5. Stable 2D prediction/delta calibration.",
        ]
    )
    if report["cluster_postprocessing_enabled"]:
        lines.extend(["6. Cluster multiplier k30.", "7. Cluster multiplier k34 second stage."])
    else:
        lines.append("6. Cluster postprocessing disabled for transfer stability.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
