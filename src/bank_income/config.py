from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PipelineConfig:
    """All paths and model settings used by the solution pipeline."""

    data_dir: Path
    output_dir: Path
    train_file: str = "train (2).csv"
    test_file: str = "test.csv"
    sample_submission_file: str = "sample_submission.csv"
    id_col: str = "id"
    target_col: str = "target"
    weight_col: str = "w"
    prediction_col: str = "predict"
    separator: str = ";"
    random_seed: int = 42
    valid_month: str | None = None
    valid_size: float = 0.2
    min_numeric_ratio: float = 0.9
    clip_min: float = 20_000.0
    clip_max: float = 1_500_000.0
    calibrate_predictions: bool = True
    use_test_for_type_inference: bool = False
    leakage_feature_cols: tuple[str, ...] = ("first_salary_income",)
    leakage_feature_prefixes: tuple[str, ...] = ("label_",)
    model_params: dict[str, Any] = field(default_factory=dict)

    @property
    def train_path(self) -> Path:
        return self.data_dir / self.train_file

    @property
    def test_path(self) -> Path:
        return self.data_dir / self.test_file

    @property
    def sample_submission_path(self) -> Path:
        return self.data_dir / self.sample_submission_file

    def resolved(self) -> "PipelineConfig":
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        self.output_dir = Path(self.output_dir).expanduser().resolve()
        return self
