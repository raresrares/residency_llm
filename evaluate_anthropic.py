"""
evaluate_anthropic.py — Evaluate Claude Sonnet 4.6 via the Anthropic API.

For structured output, uses a two-step approach:
    Step 1: Let the model reason freely (extended thinking or plain)
    Step 2: Feed reasoning back and force JSON-only answer

Usage:
    export ANTHROPIC_API_KEY="sk-ant-..."

    # Romanian free-form
    python evaluate_anthropic.py --questions ../general_med/general.json \
        --output-dir results/ro_freeform/

    # Romanian structured (two-step: think → JSON)
    python evaluate_anthropic.py --questions ../general_med/general.json \
        --output-dir results/ro_structured/ --structured

    # English free-form
    python evaluate_anthropic.py --questions results/general_en.json \
        --lang en --output-dir results/en_freeform/

    # English structured
    python evaluate_anthropic.py --questions results/general_en.json \
        --lang en --output-dir results/en_structured/ --structured

    # With extended thinking enabled
    python evaluate_anthropic.py --questions ../general_med/general.json \
        --output-dir results/ro_freeform/ --thinking
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from prompts import build_exam_prompt
from inference import parse_letters, parse_letters_json, ANSWER_JSON_SCHEMA


MODEL_ID = "claude-sonnet-4-20250514"
MODEL_NAME = "claude-sonnet-4.6"
API_URL = "https://api.anthropic.com/v1/messages"


# ---------------------------------------------------------------------------
# API call helper
# ---------------------------------------------------------------------------

def _call_api(
    messages: list[dict[str, str]],
    api_key: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    thinking: bool = False,
    thinking_budget: int = 8192,
    max_retries: int = 5,
) -> dict[str, str]:
    """
    Call the Anthropic messages API.

    Returns dict with keys:
        - "text": the final text response
        - "thinking": the thinking content (empty string if thinking disabled)
    """
    import urllib.request
    import urllib.error

    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }

    body: dict[str, Any] = {
        "model": MODEL_ID,
        "max_tokens": max_tokens,
        "messages": messages,
    }

    if thinking:
        # Extended thinking requires temperature=1 and special header
        body["temperature"] = 1.0
        body["thinking"] = {
            "type": "enabled",
            "budget_tokens": thinking_budget,
        }
        headers["anthropic-beta"] = "interleaved-thinking-2025-05-14"
    else:
        body["temperature"] = temperature

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(API_URL, data=data, headers=headers, method="POST")

    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                result = json.loads(resp.read().decode("utf-8"))

                thinking_text = ""
                response_text = ""

                for block in result.get("content", []):
                    if block.get("type") == "thinking":
                        thinking_text += block.get("thinking", "")
                    elif block.get("type") == "text":
                        response_text += block.get("text", "")

                return {
                    "text": response_text.strip(),
                    "thinking": thinking_text.strip(),
                }

        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else ""
            if e.code in (429, 529):
                wait = min(2 ** attempt * 5, 60)
                print(f"  Rate limited (HTTP {e.code}), waiting {wait}s...")
                time.sleep(wait)
                continue
            elif e.code in (500, 503):
                wait = min(2 ** attempt * 3, 30)
                print(f"  Server error (HTTP {e.code}), retrying in {wait}s...")
                time.sleep(wait)
                continue
            else:
                print(f"  API error HTTP {e.code}: {error_body[:300]}")
                raise
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt * 2
                print(f"  Error: {e}, retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise

    return {"text": "ERROR: max retries exceeded", "thinking": ""}


# ---------------------------------------------------------------------------
# Two-step structured: think first → force JSON
# ---------------------------------------------------------------------------

def _two_step_structured(
    prompt: str,
    api_key: str,
    thinking: bool = False,
) -> dict[str, str]:
    """
    Step 1: Let the model reason freely about the question.
    Step 2: Feed the reasoning back and ask for JSON-only answer.

    Returns dict with "text" (JSON answer), "thinking" (reasoning from step 1),
    and "raw_step1" (full step 1 response).
    """
    # Step 1: Reason freely
    messages_step1 = [{"role": "user", "content": prompt}]
    step1 = _call_api(
        messages_step1,
        api_key,
        max_tokens=4096 if thinking else 1024,
        thinking=thinking,
    )

    reasoning = step1["thinking"] if thinking else step1["text"]

    # Step 2: Force JSON answer using the reasoning as context
    json_instruction = (
        'Based on your reasoning above, output your final answer as JSON only.\n'
        'Format: {"answers": ["X"]} for single answer or {"answers": ["X", "Y"]} for multiple.\n'
        'Use only letters A, B, C, D, or E. Output ONLY valid JSON, nothing else.'
    )

    messages_step2 = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": reasoning},
        {"role": "user", "content": json_instruction},
    ]

    step2 = _call_api(
        messages_step2,
        api_key,
        max_tokens=100,
        temperature=0.0,
        thinking=False,  # No thinking for JSON extraction step
    )

    return {
        "text": step2["text"],
        "thinking": reasoning,
        "raw_step1": step1["text"],
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_anthropic(
    questions_path: str,
    output_dir: str = "results",
    lang: str = "ro",
    structured: bool = False,
    thinking: bool = False,
) -> pd.DataFrame:
    """Run all questions through Claude Sonnet 4.6."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY environment variable")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    # Build model name for results
    result_model_name = MODEL_NAME
    if thinking:
        result_model_name += "_thinking"
    if structured:
        result_model_name += "_structured"

    print(f"[anthropic] {len(questions)} questions from {questions_path}")
    print(f"[anthropic] Model: {result_model_name} | lang={lang} | "
          f"structured={structured} | thinking={thinking}")

    results: list[dict[str, Any]] = []
    correct_count = 0

    for i, q in enumerate(questions):
        prompt = build_exam_prompt(q, lang=lang)

        if structured:
            # Two-step: reason → force JSON
            result = _two_step_structured(prompt, api_key, thinking=thinking)
            raw = result["text"]
            reasoning = result["thinking"]
            predicted = parse_letters_json(raw)
        else:
            # Single call
            if structured is False and thinking is False:
                # Plain free-form
                messages = [{"role": "user", "content": prompt}]
                result = _call_api(messages, api_key, thinking=False)
                raw = result["text"]
                reasoning = ""
            else:
                # Free-form with thinking
                messages = [{"role": "user", "content": prompt}]
                result = _call_api(
                    messages, api_key,
                    max_tokens=8192,
                    thinking=thinking,
                )
                raw = result["text"]
                reasoning = result["thinking"]

            predicted = parse_letters(raw)

        correct_set = set(q["correct_answers"])
        is_correct = set(predicted) == correct_set

        if is_correct:
            correct_count += 1

        row: dict[str, Any] = {
            "model": result_model_name,
            "question_id": q["question_id"],
            "year": q["year"],
            "question": q["question"],
            "correct_answers": q["correct_answers"],
            "predicted_answers": predicted,
            "raw_response": raw,
            "is_correct": is_correct,
        }
        if thinking or structured:
            row["reasoning"] = reasoning

        results.append(row)

        if (i + 1) % 50 == 0:
            acc_so_far = correct_count / (i + 1) * 100
            print(f"  [{i+1}/{len(questions)}] running accuracy: {acc_so_far:.1f}%")

    accuracy = correct_count / len(results) * 100
    print(f"[anthropic] {result_model_name}  accuracy = {accuracy:.2f}%  "
          f"({correct_count}/{len(results)})")

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{result_model_name}_{ts}"
    csv_path = output_dir / f"results_{stem}.csv"
    json_path = output_dir / f"results_{stem}.json"

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print(f"[anthropic] Saved → {csv_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Evaluate Claude Sonnet 4.6")
    parser.add_argument("--questions", required=True, help="Path to questions JSON")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    parser.add_argument("--lang", default="ro", choices=["ro", "en"])
    parser.add_argument("--structured", action="store_true",
                        help="Two-step structured: reason freely, then force JSON")
    parser.add_argument("--thinking", action="store_true",
                        help="Enable Claude extended thinking")
    args = parser.parse_args()

    evaluate_anthropic(
        questions_path=args.questions,
        output_dir=args.output_dir,
        lang=args.lang,
        structured=args.structured,
        thinking=args.thinking,
    )


if __name__ == "__main__":
    main()
