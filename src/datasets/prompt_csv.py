"""Shared helpers for per-dimension prompt CSV files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

PROMPT_CSV_HEADER = ("img_name", "prompt")


def write_prompt_csv(path: str | Path, rows: Iterable[tuple[str, str]]) -> None:
    """Write a prompt CSV with a stable English header."""

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PROMPT_CSV_HEADER)
        for img_name, prompt in rows:
            writer.writerow((str(img_name), str(prompt)))


def read_prompt_csv(path: str | Path) -> list[tuple[str, str]]:
    """Read prompt rows, accepting both headered and legacy headerless CSV files."""

    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if row]

    if not rows:
        return []

    data_rows = rows[1:] if _is_prompt_csv_header(rows[0]) else rows
    parsed_rows: list[tuple[str, str]] = []
    for row in data_rows:
        if len(row) < 2:
            continue
        img_name = str(row[0]).strip()
        prompt = str(row[1]).strip()
        if not img_name or not prompt:
            continue
        parsed_rows.append((img_name, prompt))
    return parsed_rows


def normalize_prompt_csv(path: str | Path) -> list[tuple[str, str]]:
    """Normalize a prompt CSV in-place so it always carries the English header."""

    csv_path = Path(path)
    rows = read_prompt_csv(csv_path)
    write_prompt_csv(csv_path, rows)
    return rows


def _is_prompt_csv_header(row: list[str]) -> bool:
    if len(row) < 2:
        return False
    first = str(row[0]).strip().lower()
    second = str(row[1]).strip().lower()
    return (first, second) == PROMPT_CSV_HEADER
