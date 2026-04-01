"""Normalize per-dimension prompt CSV files to use an English header."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.datasets.prompt_csv import normalize_prompt_csv


DEFAULT_CSVS = (
    "data/prepared_position/prompts_position.csv",
    "data/prepared_size/prompts_size.csv",
    "data/prepared_rotation/prompts_rotation.csv",
    "data/prepared_opacity/prompts_opacity.csv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add or normalize the English header for per-dimension prompt CSV files.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="CSV paths to normalize. Defaults to the four prepared dimension prompt CSVs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    targets = args.paths or list(DEFAULT_CSVS)

    for raw_path in targets:
        csv_path = Path(raw_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Prompt CSV not found: {csv_path}")
        rows = normalize_prompt_csv(csv_path)
        print(f"normalized {csv_path} ({len(rows)} rows)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
