#!/usr/bin/env python3
"""
add_partial_scores.py — Add partial_score column to existing result CSVs.

Usage:
    # Single file
    python add_partial_scores.py results/ro_freeform/results_qwen3-32b-thinking_20260404.csv

    # All CSVs in a directory
    python add_partial_scores.py results/ro_freeform/*.csv

    # All conditions
    python add_partial_scores.py results/ro_freeform/*.csv results/ro_structured/*.csv \
        results/en_freeform/*.csv results/en_structured/*.csv

Partial scoring (0-5 points per question):
    For each option A-E:
        +1 if correctly selected (option is correct AND you picked it)
        +1 if correctly omitted (option is incorrect AND you didn't pick it)
        0  otherwise
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pandas as pd


ALL_OPTIONS = {"A", "B", "C", "D", "E"}


def parse_answers(answer_str) -> list[str]:
    """Parse stored answer string into list of letters."""
    if pd.isna(answer_str):
        return []
    s = str(answer_str)
    if s.startswith("["):
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            pass
    cleaned = s.strip("[]").replace("'", "").replace('"', "")
    return [a.strip().upper() for a in cleaned.split(",") if a.strip()]


def partial_score(correct: list[str], predicted: list[str]) -> int:
    """Compute partial score (0-5) for a single question."""
    correct_set = set(correct)
    predicted_set = set(predicted)
    score = 0
    for option in ALL_OPTIONS:
        if (option in correct_set) == (option in predicted_set):
            score += 1
    return score


def process_csv(csv_path: str | Path) -> None:
    """Add partial_score column to a CSV and overwrite it."""
    path = Path(csv_path)
    df = pd.read_csv(path)

    if "partial_score" in df.columns:
        print(f"  {path.name}: already has partial_score, recalculating…")

    df["partial_score"] = df.apply(
        lambda row: partial_score(
            parse_answers(row["correct_answers"]),
            parse_answers(row["predicted_answers"]),
        ),
        axis=1,
    )

    avg = df["partial_score"].mean()
    acc = df["is_correct"].mean() * 100

    df.to_csv(path, index=False, encoding="utf-8")
    print(f"  {path.name}: accuracy={acc:.1f}%  avg_partial={avg:.2f}/5  (saved)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python add_partial_scores.py <csv_file> [csv_file ...]")
        sys.exit(1)

    files = sys.argv[1:]
    print(f"Processing {len(files)} file(s)…\n")

    for f in files:
        process_csv(f)

    print("\nDone.")


if __name__ == "__main__":
    main()
