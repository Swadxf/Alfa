from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import PipelineConfig


NA_TOKENS = {"", "nan", "NaN", "None", "none", "NULL", "null"}


def read_raw_csv(path: Path, sep: str = ";") -> pd.DataFrame:
    """Read a raw competition CSV without implicit numeric conversion."""

    return pd.read_csv(
        path,
        sep=sep,
        dtype=str,
        keep_default_na=False,
        na_values=[],
        low_memory=False,
    )


def load_competition_data(config: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = read_raw_csv(config.train_path, sep=config.separator)
    test = read_raw_csv(config.test_path, sep=config.separator)
    sample_submission = read_raw_csv(config.sample_submission_path, sep=config.separator)
    validate_schema(train, test, sample_submission, config)
    return train, test, sample_submission


def validate_schema(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    config: PipelineConfig,
) -> None:
    required_train = {config.id_col, config.target_col, config.weight_col}
    missing_train = sorted(required_train - set(train.columns))
    if missing_train:
        raise ValueError(f"Missing columns in train: {missing_train}")

    required_test = {config.id_col}
    missing_test = sorted(required_test - set(test.columns))
    if missing_test:
        raise ValueError(f"Missing columns in test: {missing_test}")

    missing_sample = sorted({config.id_col, config.prediction_col} - set(sample_submission.columns))
    if missing_sample:
        raise ValueError(f"Missing columns in sample_submission: {missing_sample}")

    train_features = set(train.columns) - {config.target_col, config.weight_col}
    test_features = set(test.columns)
    if train_features != test_features:
        only_train = sorted(train_features - test_features)
        only_test = sorted(test_features - train_features)
        raise ValueError(f"Train/test feature mismatch. Only train: {only_train}; only test: {only_test}")
