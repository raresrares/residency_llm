"""
translate_experiment.py — Translate-then-evaluate experiment.

Pipeline:
    1. Translate Romanian questions + answers → English using Seed-X-PPO-7B
    2. Save the translated question set as a new JSON
    3. Evaluate any LLM on the English version

Usage:
    # Step 1: Translate
    python run_pipeline.py translate --questions general.json --output-dir results/

    # Step 2: Evaluate on translated questions (use any model)
    python run_pipeline.py evaluate --model qwen3-32b-thinking \
        --questions results/general_en.json --output-dir results/
"""

from __future__ import annotations

import json
import copy
from pathlib import Path
from typing import Any

from vllm import SamplingParams

from config import get_model
from inference import load_model


# ---------------------------------------------------------------------------
# Seed-X prompt format
# ---------------------------------------------------------------------------

def _seedx_prompt(text: str, src_lang: str = "ro", tgt_lang: str = "en") -> str:
    """
    Build a Seed-X translation prompt.

    Seed-X expects:
        Translate the following {SRC} sentence into {TGT}:\n{text} <{tgt_tag}>

    No chat template — raw string prompts only.
    """
    lang_names = {
        "ro": "Romanian", "en": "English", "de": "German", "fr": "French",
        "es": "Spanish", "it": "Italian", "zh": "Chinese", "ja": "Japanese",
        "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic",
    }
    src_name = lang_names.get(src_lang, src_lang)
    tgt_name = lang_names.get(tgt_lang, tgt_lang)
    return f"Translate the following {src_name} sentence into {tgt_name}:\n{text} <{tgt_lang}>"


# ---------------------------------------------------------------------------
# Batch translate
# ---------------------------------------------------------------------------

def translate_questions(
    questions_path: str | Path,
    output_dir: str | Path = "results",
    translator_model: str = "seed-x-ppo-7b",
    src_lang: str = "ro",
    tgt_lang: str = "en",
) -> Path:
    """
    Translate all questions and answer choices from Romanian to English
    using Seed-X.

    Parameters
    ----------
    questions_path : path
        Original Romanian question JSON.
    output_dir : path
        Where to write the translated JSON.
    translator_model : str
        Key into MODEL_REGISTRY (default: seed-x-ppo-7b).
    src_lang, tgt_lang : str
        ISO-639-1 language codes.

    Returns
    -------
    Path to the translated JSON file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load questions
    with open(questions_path, "r", encoding="utf-8") as f:
        questions: list[dict[str, Any]] = json.load(f)
    print(f"[translate] Loaded {len(questions)} questions from {questions_path}")

    # Collect every piece of text that needs translation.
    # We'll batch everything in one pass for efficiency.
    texts_to_translate: list[str] = []
    text_map: list[tuple[int, str]] = []  # (question_idx, field_key)

    for i, q in enumerate(questions):
        # question text
        texts_to_translate.append(q["question"])
        text_map.append((i, "question"))
        # each answer choice
        for j, ans in enumerate(q["answers"]):
            texts_to_translate.append(ans["text"])
            text_map.append((i, f"answer_{j}"))

    print(f"[translate] {len(texts_to_translate)} text segments to translate")

    # Load Seed-X
    cfg = get_model(translator_model)
    llm = load_model(cfg)

    # Build prompts
    if "seed-x" in translator_model:
        # Seed-X raw prompt format (no chat template)
        prompts = [_seedx_prompt(t, src_lang, tgt_lang) for t in texts_to_translate]
        use_chat = False
    else:
        # Generic LLM translation prompt
        lang_names = {"ro": "Romanian", "en": "English", "de": "German", "fr": "French"}
        src_name = lang_names.get(src_lang, src_lang)
        tgt_name = lang_names.get(tgt_lang, tgt_lang)
        prompts = [
            f"Translate the following {src_name} text to {tgt_name}. "
            f"Output ONLY the translation, nothing else.\n\n{t}"
            for t in texts_to_translate
        ]
        use_chat = cfg.use_chat_template

    # Sampling
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=cfg.max_new_tokens,
        skip_special_tokens=True,
    )

    print(f"[translate] Running batch translation …")
    from inference import batch_generate
    translations = batch_generate(
        llm, prompts, sampling_params=sampling,
        use_chat_template=use_chat,
        enable_thinking=cfg.enable_thinking,
    )
    # Map translations back into the question structure
    translated_questions = copy.deepcopy(questions)
    for (qi, field_key), translated in zip(text_map, translations):
        if field_key == "question":
            translated_questions[qi]["question"] = translated
        elif field_key.startswith("answer_"):
            ans_idx = int(field_key.split("_")[1])
            translated_questions[qi]["answers"][ans_idx]["text"] = translated

    # Save
    stem = Path(questions_path).stem
    out_path = output_dir / f"{stem}_{tgt_lang}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(translated_questions, f, indent=2, ensure_ascii=False)

    print(f"[translate] Saved translated questions → {out_path}")
    return out_path
