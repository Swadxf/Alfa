from __future__ import annotations

import argparse
import sys
from pathlib import Path

import catboost
import numpy
import pandas
import sklearn


ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = ("train (2).csv", "test.csv", "sample_submission.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check data and dependencies")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    # Проверяем входные файлы и схему submit.
    missing = [name for name in REQUIRED_FILES if not (args.data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing data files: {missing}")
    train = pandas.read_csv(args.data_dir / "train (2).csv", sep=";", nrows=5)
    test = pandas.read_csv(args.data_dir / "test.csv", sep=";", usecols=["id"])
    sample = pandas.read_csv(args.data_dir / "sample_submission.csv", sep=";", dtype={"id": str})
    required_train = {"id", "dt", "target", "w"}
    if not required_train.issubset(train.columns):
        raise ValueError(f"Train misses columns: {sorted(required_train - set(train.columns))}")
    if not test["id"].astype(str).equals(sample["id"].astype(str)):
        raise ValueError("Test and sample IDs are not aligned")
    print(f"Python: {sys.version.split()[0]}")
    print(f"pandas: {pandas.__version__}")
    print(f"numpy: {numpy.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"catboost: {catboost.__version__}")
    print(f"Rows: train schema OK, test={len(test)}, sample={len(sample)}")


if __name__ == "__main__":
    main()

