"""
inference.py — vLLM offline batch inference engine.

Loads a model once via ``vllm.LLM`` and exposes a thin ``generate`` wrapper
that accepts plain-text prompts or chat-template messages.

Supports Qwen3 thinking / non-thinking mode via ``enable_thinking``.
Supports JSON structured output via ``--structured`` flag.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from vllm import LLM, SamplingParams

from config import ModelConfig, VALID_LETTERS


# ---------------------------------------------------------------------------
# Think-block stripping
# ---------------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove ``<think>…</think>`` blocks and return the final answer."""
    return _THINK_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# JSON structured output schema
# ---------------------------------------------------------------------------
ANSWER_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["A", "B", "C", "D", "E"],
            },
            "minItems": 1,
            "maxItems": 5,
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_model(cfg: ModelConfig) -> LLM:
    """Instantiate a vLLM ``LLM`` from a ``ModelConfig``."""
    kwargs: dict[str, Any] = dict(
        model=cfg.hf_id,
        dtype=cfg.dtype,
        tensor_parallel_size=cfg.tensor_parallel_size,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        trust_remote_code=cfg.trust_remote_code,
        **cfg.extra_vllm_kwargs,
    )
    if cfg.max_model_len is not None:
        kwargs["max_model_len"] = cfg.max_model_len

    print(f"[inference] Loading {cfg.hf_id}  (TP={cfg.tensor_parallel_size}) …")
    llm = LLM(**kwargs)
    print(f"[inference] Model ready.")
    return llm


def build_sampling_params(
    max_tokens: int = 50,
    temperature: float = 0.0,
    *,
    thinking: bool = False,
    structured: bool = False,
) -> SamplingParams:
    """
    Return sampling params.

    For thinking models Qwen3 recommends temperature=0.6, top_p=0.95,
    top_k=20.  For non-thinking we use greedy (temperature=0).
    When ``structured=True``, attaches a JSON guided decoding constraint.
    """
    so = None
    if structured:
        from vllm.sampling_params import StructuredOutputsParams
        so = StructuredOutputsParams(json=ANSWER_JSON_SCHEMA)

    if thinking:
        return SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=max_tokens,
            structured_outputs=so,
        )
    return SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        structured_outputs=so,
    )

def batch_generate(
    llm: LLM,
    prompts: Sequence[str],
    sampling_params: SamplingParams | None = None,
    *,
    use_chat_template: bool = False,
    enable_thinking: bool | None = None,
) -> list[str]:
    """
    Run batch inference and return a list of generated text strings.

    Parameters
    ----------
    llm : vllm.LLM
        A loaded vLLM engine.
    prompts : sequence of str
        Raw prompt strings **or** user-message strings when
        *use_chat_template* is ``True``.
    sampling_params : SamplingParams, optional
        Defaults to greedy decoding with ``max_tokens=50``.
    use_chat_template : bool
        If ``True``, each prompt is wrapped in the tokenizer's chat
        template before generation.
    enable_thinking : bool or None
        Passed to ``apply_chat_template`` for Qwen3 models.
        ``None`` means don't pass the kwarg at all.
    """
    if sampling_params is None:
        sampling_params = build_sampling_params()

    if use_chat_template:
        tokenizer = llm.get_tokenizer()
        formatted: list[str] = []
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            tpl_kwargs: dict[str, Any] = dict(
                tokenize=False,
                add_generation_prompt=True,
            )
            if enable_thinking is not None:
                tpl_kwargs["enable_thinking"] = enable_thinking
            text = tokenizer.apply_chat_template(messages, **tpl_kwargs)
            formatted.append(text)
        prompts = formatted

    outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=True)

    results: list[str] = []
    for out in outputs:
        text = out.outputs[0].text.strip()
        # If thinking was enabled, strip <think> blocks to get the answer
        if enable_thinking:
            text = strip_thinking(text)
        results.append(text)

    return results


def parse_letters(raw: str) -> list[str]:
    """
    Extract unique answer letters (A-E) from a raw generation, preserving
    first-occurrence order.  Strips any residual ``<think>`` blocks first.
    """
    clean = strip_thinking(raw)
    seen: set[str] = set()
    letters: list[str] = []
    for ch in clean.upper():
        if ch in VALID_LETTERS and ch not in seen:
            seen.add(ch)
            letters.append(ch)
    return letters if letters else ["UNKNOWN"]


def parse_letters_json(raw: str) -> list[str]:
    """
    Parse structured JSON output like ``{"answers": ["A", "C"]}``
    and return the list of letters.  Falls back to ``parse_letters``
    if JSON parsing fails.
    """
    clean = strip_thinking(raw)
    try:
        data = json.loads(clean)
        answers = data.get("answers", [])
        letters = [a.upper() for a in answers if a.upper() in VALID_LETTERS]
        if letters:
            return letters
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    # Fallback to regex-based extraction
    return parse_letters(raw)
