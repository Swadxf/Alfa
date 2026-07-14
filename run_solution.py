from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from solution.pipeline import run_solution


VARIANT = "public_best"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Alfa_var1 from raw CSV to submission.csv")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--preset", choices=("full", "smoke"), default="full")
    parser.add_argument("--thread-count", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or ROOT / "outputs" / args.preset

    # Полный запуск обучает модели и создаёт submit.
    report = run_solution(
        data_dir=args.data_dir,
        output_dir=output_dir,
        variant=VARIANT,
        preset=args.preset,
        thread_count=args.thread_count,
    )
    if args.preset == "full":
        shutil.copy2(report["submission_path"], ROOT / "submission.csv")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

