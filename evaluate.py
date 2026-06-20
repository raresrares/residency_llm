"""
evaluate.py — Run a model on an exam JSON and produce scored results.

Core evaluation loop:
    load questions → build prompts → batch generate → score → save

For thinking models + structured output, uses a two-step approach:
    Step 1: Generate freely with thinking enabled (no JSON constraint)
    Step 2: Feed reasoning back as context, generate with JSON constraint

For non-thinking models + structured:
    Single pass with JSON constraint applied directly.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import ModelConfig, get_model
from inference import (
    load_model,
    batch_generate,
    build_sampling_params,
    parse_letters,
    parse_letters_json,
    strip_thinking,
    ANSWER_JSON_SCHEMA,
)
from prompts import build_exam_prompt


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_questions(filepath: str | Path) -> list[dict[str, Any]]:
    """Load the exam question JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# Two-step: think → structured JSON
# ---------------------------------------------------------------------------

def _two_step_thinking_structured(
    llm,
    cfg: ModelConfig,
    prompts: list[str],
) -> list[tuple[str, str]]:
    """
    Step 1: Let the model think freely (no JSON constraint).
    Step 2: Build new prompts with the reasoning as context,
            generate with JSON structured constraint.

    Returns list of (json_answer, reasoning) tuples.
    """
    # Step 1: Reason freely with thinking
    print("[evaluate] Step 1/2: Generating reasoning (thinking enabled, no constraint)…")
    thinking_sampling = build_sampling_params(
        max_tokens=cfg.max_new_tokens,
        thinking=True,
        structured=False,
    )

    raw_thinking_outputs = batch_generate(
        llm,
        prompts,
        sampling_params=thinking_sampling,
        use_chat_template=cfg.use_chat_template,
        enable_thinking=True,
    )

    # raw_thinking_outputs already have <think> blocks stripped by batch_generate
    # But we need the full output to extract reasoning. Re-generate without stripping.
    # Actually, batch_generate strips and returns the final answer.
    # The reasoning is lost. We need to get it differently.

    # Re-run without stripping — generate raw outputs
    thinking_sampling_raw = build_sampling_params(
        max_tokens=cfg.max_new_tokens,
        thinking=True,
        structured=False,
    )

    # Generate raw (don't strip thinking)
    tokenizer = llm.get_tokenizer()
    formatted: list[str] = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        tpl_kwargs = dict(tokenize=False, add_generation_prompt=True)
        if cfg.enable_thinking is not None:
            tpl_kwargs["enable_thinking"] = True
        text = tokenizer.apply_chat_template(messages, **tpl_kwargs)
        formatted.append(text)

    from vllm import SamplingParams
    raw_outputs_obj = llm.generate(formatted, sampling_params=thinking_sampling_raw, use_tqdm=True)
    raw_full_outputs = [out.outputs[0].text.strip() for out in raw_outputs_obj]

    # Extract reasoning (content inside <think>...</think>) and answer
    import re
    think_re = re.compile(r"<think>(.*?)</think>", re.DOTALL)

    reasonings: list[str] = []
    for raw in raw_full_outputs:
        match = think_re.search(raw)
        if match:
            reasonings.append(match.group(1).strip())
        else:
            # No think block — use the whole output as reasoning
            reasonings.append(raw)

    # Step 2: Build prompts with reasoning context, force JSON
    print("[evaluate] Step 2/2: Forcing JSON answers (structured constraint)…")

    json_instruction = (
        'Based on your reasoning, output your final answer as JSON only.\n'
        'Format: {"answers": ["X"]} for single answer or '
        '{"answers": ["X", "Y"]} for multiple answers.\n'
        'Use only letters A, B, C, D, or E. Output ONLY valid JSON.'
    )

    step2_prompts: list[str] = []
    for original_prompt, reasoning in zip(prompts, reasonings):
        # Build a multi-turn style prompt:
        # user: original question
        # assistant: reasoning
        # user: now give JSON
    
        print(original_prompt)
        print(reasoning)
        step2_prompt = (
            f"{original_prompt}\n\n"
            f"Reasoning: {reasoning}\n\n"
            f"{json_instruction}"
        )
        step2_prompts.append(step2_prompt)

    json_sampling = build_sampling_params(
        max_tokens=100,
        thinking=False,
        structured=True,
    )

    json_outputs = batch_generate(
        llm,
        step2_prompts,
        sampling_params=json_sampling,
        use_chat_template=cfg.use_chat_template,
        enable_thinking=False,
    )

    return list(zip(json_outputs, reasonings))


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def evaluate(
    model_name: str,
    questions_path: str | Path,
    output_dir: str | Path = "results",
    lang: str = "ro",
    structured: bool = False,
) -> pd.DataFrame:
    """
    End-to-end evaluation of one model on one question set.

    Parameters
    ----------
    model_name : str
        Key into ``MODEL_REGISTRY``.
    questions_path : path
        Path to the exam JSON file.
    output_dir : path
        Directory where CSV + JSON results are written.
    lang : str
        Prompt language: ``"ro"`` (default) or ``"en"`` (for translated questions).
    structured : bool
        If ``True``, use JSON structured output.
        For thinking models: two-step (think freely → force JSON).
        For non-thinking models: single-pass JSON constraint.

    Returns
    -------
    DataFrame with per-question results.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg: ModelConfig = get_model(model_name)

    # 1. Load questions
    questions = load_questions(questions_path)
    print(f"[evaluate] {len(questions)} questions from {questions_path}")

    # 2. Load model
    llm = load_model(cfg)
    is_thinking = cfg.enable_thinking is True

    # 3. Build prompts
    prompts = [build_exam_prompt(q, lang=lang) for q in questions]

    if structured and is_thinking:
        # ── Two-step: think freely → force JSON ──
        print(f"[evaluate] Two-step structured: think → JSON")
        pairs = _two_step_thinking_structured(llm, cfg, prompts)

        results: list[dict[str, Any]] = []
        correct_count = 0
        result_model_name = f"{model_name}_structured"

        for q, (json_raw, reasoning) in zip(questions, pairs):
            predicted = parse_letters_json(json_raw)
            correct_set = set(q["correct_answers"])
            is_correct = set(predicted) == correct_set

            if is_correct:
                correct_count += 1

            results.append({
                "model": result_model_name,
                "question_id": q["question_id"],
                "year": q["year"],
                "question": q["question"],
                "correct_answers": q["correct_answers"],
                "predicted_answers": predicted,
                "raw_response": json_raw,
                "reasoning": reasoning,
                "is_correct": is_correct,
            })

    else:
        # ── Single pass (non-thinking structured OR any free-form) ──
        sampling = build_sampling_params(
            max_tokens=cfg.max_new_tokens,
            thinking=is_thinking,
            structured=structured if not is_thinking else False,
        )

        if structured:
            prompt_suffix = '\n\nRespond with JSON: {"answers": ["X"]} or {"answers": ["X", "Y"]}'
            prompts = [p + prompt_suffix for p in prompts]
            print(f"[evaluate] Structured JSON output enabled (single pass)")

        raw_outputs = batch_generate(
            llm,
            prompts,
            sampling_params=sampling,
            use_chat_template=cfg.use_chat_template,
            enable_thinking=cfg.enable_thinking,
        )

        results = []
        correct_count = 0
        parser = parse_letters_json if structured else parse_letters
        result_model_name = f"{model_name}_structured" if structured else model_name

        for q, raw in zip(questions, raw_outputs):
            predicted = parser(raw)
            correct_set = set(q["correct_answers"])
            is_correct = set(predicted) == correct_set

            if is_correct:
                correct_count += 1

            results.append({
                "model": result_model_name,
                "question_id": q["question_id"],
                "year": q["year"],
                "question": q["question"],
                "correct_answers": q["correct_answers"],
                "predicted_answers": predicted,
                "raw_response": raw,
                "is_correct": is_correct,
            })

    accuracy = correct_count / len(results) * 100
    print(f"[evaluate] {result_model_name}  accuracy = {accuracy:.2f}%  "
          f"({correct_count}/{len(results)})")

    # Persist
    ts = _timestamp()
    stem = f"{result_model_name}_{ts}"
    csv_path = output_dir / f"results_{stem}.csv"
    json_path = output_dir / f"results_{stem}.json"

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print(f"[evaluate] Saved → {csv_path}")
    print(f"[evaluate] Saved → {json_path}")

    return df
