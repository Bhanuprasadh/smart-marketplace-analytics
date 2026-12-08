"""Shared helpers for Streamlit UI panels."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SESSIONS_DIR = ROOT / "artifacts" / "sessions"
MILESTONES_DIR = ROOT / "artifacts" / "milestones"


def load_csv_rows(filename: str) -> list[dict[str, str]]:
    path = RESULTS_DIR / filename
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
