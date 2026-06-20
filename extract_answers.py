"""
extract_answers.py — Re-extract answer letters from raw model responses.

Uses a lightweight LLM (e.g. Llama-3-8B) to parse verbose or messy
generations into clean letter lists.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pandas as pd

from config import ModelConfig, get_model
from inference import load_model, batch_generate, build_sampling_params, parse_letters
from prompts import build_extraction_prompt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_answer_str(answer_str: Any) -> list[str]:
    """Parse a stored answer string (from CSV) into a list of letters."""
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


# ---------------------------------------------------------------------------
# Main re-extraction routine
# ---------------------------------------------------------------------------

def reprocess_csv(
    csv_path: str | Path,
    output_path: str | Path,
    extractor_model_name: str = "llama-3-8b",
) -> pd.DataFrame:
    """
    Read an existing results CSV, re-extract predicted answers using a
    secondary LLM, recalculate correctness, and save.

    Parameters
    ----------
    csv_path : path
        CSV with at least columns: ``raw_response``, ``question``,
        ``correct_answers``, ``predicted_answers``, ``is_correct``.
    output_path : path
        Where to write the updated CSV.
    extractor_model_name : str
        Key into ``MODEL_REGISTRY`` for the extraction model.

    Returns
    -------
    DataFrame with updated ``predicted_answers`` and ``is_correct``.
    """
    df = pd.read_csv(csv_path)
    print(f"[extract] Loaded {len(df)} rows from {csv_path}")

    cfg: ModelConfig = get_model(extractor_model_name)
    llm = load_model(cfg)
    sampling = build_sampling_params(max_tokens=cfg.max_new_tokens, temperature=0.0)

    # Build extraction prompts
    extraction_prompts: list[str] = []
    for _, row in df.iterrows():
        q_data = {
            "question": row["question"],
            "correct_answers": _parse_answer_str(row["correct_answers"]),
        }
        extraction_prompts.append(
            build_extraction_prompt(row["raw_response"], q_data)
        )

    # Batch generate
    raw_outputs = batch_generate(
        llm,
        extraction_prompts,
        sampling_params=sampling,
        use_chat_template=cfg.use_chat_template,
    )

    # Parse and update
    new_predicted: list[list[str]] = []
    new_correct: list[bool] = []
    for idx, raw in enumerate(raw_outputs):
        letters = parse_letters(raw)
        correct_set = set(_parse_answer_str(df.at[idx, "correct_answers"]))
        new_predicted.append(letters)
        new_correct.append(set(letters) == correct_set)

    df["predicted_answers"] = [str(p) for p in new_predicted]
    df["is_correct"] = new_correct

    df.to_csv(output_path, index=False, encoding="utf-8")

    accuracy = sum(new_correct) / len(new_correct) * 100
    print(f"[extract] New accuracy: {accuracy:.2f}%")
    print(f"[extract] Saved → {output_path}")

    return df
