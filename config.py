"""
config.py — Model registry and shared constants.

Add / remove models here.  Everything else imports from this file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
HF_CACHE: str = os.environ.get(
    "HF_HOME", "/export/projects/nlp/.cache"
)
os.environ["HF_HOME"] = HF_CACHE

VALID_LETTERS: list[str] = ["A", "B", "C", "D", "E"]


# ---------------------------------------------------------------------------
# Model dataclass
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Configuration for a single model."""

    name: str
    hf_id: str                                 # HuggingFace model identifier
    tensor_parallel_size: int = 1              # number of GPUs for TP
    max_model_len: int | None = None           # context-window cap (None = auto)
    dtype: str = "bfloat16"                    # "float16", "bfloat16", "auto"
    gpu_memory_utilization: float = 0.90       # vLLM KV-cache fraction
    trust_remote_code: bool = True
    use_chat_template: bool = True             # apply tokenizer chat template
    max_new_tokens: int = 50                   # generation budget
    enable_thinking: bool | None = None        # None = don't pass; True/False for Qwen3
    extra_vllm_kwargs: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Model registry — add / comment-out entries as needed
# ---------------------------------------------------------------------------
MODEL_REGISTRY: dict[str, ModelConfig] = {
    # --- Original evaluation models (from notebook) -------------------------
    "mistral-7b": ModelConfig(
        name="mistral-7b",
        hf_id="mistralai/Mistral-7B-Instruct-v0.3",
        max_model_len=8192,
    ),
    "qwen3-14b": ModelConfig(
        name="qwen3-14b",
        hf_id="Qwen/Qwen3-14B",
        max_model_len=8192,
        enable_thinking=False,
    ),
    "qwen-2.5-72b": ModelConfig(
        name="qwen-2.5-72b",
        hf_id="Qwen/Qwen2.5-72B-Instruct",
        tensor_parallel_size=2,
        max_model_len=8192,
    ),
    "llama-3.1-nemotron-70b": ModelConfig(
        name="llama-3.1-nemotron-70b",
        hf_id="nvidia/Llama-3.1-Nemotron-70B-Instruct-HF",
        tensor_parallel_size=2,
        max_model_len=8192,
    ),
    "gemma-3-27b": ModelConfig(
        name="gemma-3-27b",
        hf_id="google/gemma-3-27b-it",
        tensor_parallel_size=2,
        max_model_len=8192,
    ),
    "aya-expanse-32b": ModelConfig(
        name="aya-expanse-32b",
        hf_id="CohereLabs/aya-expanse-32b",
        tensor_parallel_size=2,
        max_model_len=8192,
    ),

    # --- Thinking models ----------------------------------------------------
    "qwen3-32b-thinking": ModelConfig(
        name="qwen3-32b-thinking",
        hf_id="Qwen/Qwen3-32B",
        tensor_parallel_size=2,
        max_model_len=32768,
        max_new_tokens=8192,
        enable_thinking=True,
    ),
    "qwen3-32b-nothink": ModelConfig(
        name="qwen3-32b-nothink",
        hf_id="Qwen/Qwen3-32B",
        tensor_parallel_size=2,
        max_model_len=8192,
        enable_thinking=False,
    ),
    "qwen3-next-80b-thinking": ModelConfig(
        name="qwen3-next-80b-thinking",
        hf_id="Qwen/Qwen3-Next-80B-A3B-Thinking",
        tensor_parallel_size=4,
        max_model_len=32768,
        max_new_tokens=8192,
        enable_thinking=True,
    ),
    "qwen3-next-80b-instruct": ModelConfig(
        name="qwen3-next-80b-instruct",
        hf_id="Qwen/Qwen3-Next-80B-A3B-Instruct",
        tensor_parallel_size=4,
        max_model_len=8192,
        enable_thinking=False,
    ),

    # --- Translation model (Seed-X) ----------------------------------------
    "seed-x-ppo-7b": ModelConfig(
        name="seed-x-ppo-7b",
        hf_id="ByteDance-Seed/Seed-X-PPO-7B",
        tensor_parallel_size=1,
        max_model_len=4096,
        max_new_tokens=512,
        use_chat_template=False,
        gpu_memory_utilization=0.95,
    ),

    # --- Additional cached models -------------------------------------------
    "mistral-small-24b": ModelConfig(
        name="mistral-small-24b",
        hf_id="mistralai/Mistral-Small-24B-Instruct-2501",
        tensor_parallel_size=2,
        max_model_len=8192,
    ),
    "phi-4": ModelConfig(
        name="phi-4",
        hf_id="microsoft/phi-4",
        max_model_len=8192,
    ),
    "llama-3.3-70b": ModelConfig(
        name="llama-3.3-70b",
        hf_id="meta-llama/Llama-3.3-70B-Instruct",
        tensor_parallel_size=4,
        max_model_len=8192,
    ),
    "gemma-2-9b": ModelConfig(
        name="gemma-2-9b",
        hf_id="google/gemma-2-9b-it",
        max_model_len=8192,
    ),
    "gemma-3-4b": ModelConfig(
        name="gemma-3-4b",
        hf_id="google/gemma-3-4b-it",
        max_model_len=8192,
    ),
    "qwen-2.5-32b": ModelConfig(
        name="qwen-2.5-32b",
        hf_id="Qwen/Qwen2.5-32B-Instruct",
        tensor_parallel_size=2,
        max_model_len=8192,
    ),
    "qwen-2.5-14b": ModelConfig(
        name="qwen-2.5-14b",
        hf_id="Qwen/Qwen2.5-14B-Instruct",
        max_model_len=8192,
    ),
    "qwen-2.5-7b": ModelConfig(
        name="qwen-2.5-7b",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        max_model_len=8192,
    ),
    "qwen3-32b": ModelConfig(
        name="qwen3-32b",
        hf_id="Qwen/Qwen3-32B",
        tensor_parallel_size=2,
        max_model_len=8192,
        enable_thinking=False,
    ),
    "qwen3-8b": ModelConfig(
        name="qwen3-8b",
        hf_id="Qwen/Qwen3-8B",
        max_model_len=8192,
        enable_thinking=False,
    ),
    "qwen3-4b": ModelConfig(
        name="qwen3-4b",
        hf_id="Qwen/Qwen3-4B",
        max_model_len=8192,
        enable_thinking=False,
    ),
    "llama-3.1-8b": ModelConfig(
        name="llama-3.1-8b",
        hf_id="meta-llama/Llama-3.1-8B-Instruct",
        max_model_len=8192,
    ),
    "gpt-oss-20b": ModelConfig(
        name="gpt-oss-20b",
        hf_id="openai/gpt-oss-20b",
        tensor_parallel_size=2,
        max_model_len=8192,
    ),
    "aya-23-8b": ModelConfig(
        name="aya-23-8b",
        hf_id="CohereLabs/aya-23-8B",
        max_model_len=8192,
    ),
    "ro-gemma2-9b": ModelConfig(
        name="ro-gemma2-9b",
        hf_id="OpenLLM-Ro/RoGemma2-9b-Instruct-2025-04-23",
        max_model_len=8192,
    ),
    "ro-llama3-8b": ModelConfig(
        name="ro-llama3-8b",
        hf_id="OpenLLM-Ro/RoLlama3-8b-Instruct-DPO",
        max_model_len=8192,
    ),

    # --- answer-extraction helper model (lightweight) -----------------------
    "llama-3-8b": ModelConfig(
        name="llama-3-8b",
        hf_id="meta-llama/Meta-Llama-3-8B-Instruct",
        max_model_len=4096,
        max_new_tokens=20,
    ),
}


def get_model(name: str) -> ModelConfig:
    """Retrieve a ModelConfig by its short name."""
    if name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(
            f"Unknown model '{name}'.  Available: {available}"
        )
    return MODEL_REGISTRY[name]
