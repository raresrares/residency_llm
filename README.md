# Romanian Medical Exam — LLM Evaluation Pipeline (vLLM)

Evaluates LLMs on Romanian biomedical multiple-choice questions using **vLLM** for
fast offline batch inference.

## Project Structure

```
├── config.py                 # Model registry & shared constants
├── prompts.py                # Prompt construction (RO + EN, exam + extraction)
├── inference.py              # vLLM batch inference engine (thinking mode support)
├── evaluate.py               # Scoring & result persistence
├── extract_answers.py        # Re-extract answers via a second LLM
├── translate_experiment.py   # Translate RO→EN with Seed-X, then evaluate
├── visualize.py              # Publication-quality figures & stats
├── run_pipeline.py           # CLI entry point
└── run.sh                    # Apptainer wrapper
```

## Quick Start

```bash
# List all available models (with thinking mode info)
python run_pipeline.py models

# Evaluate a model on Romanian questions
python run_pipeline.py evaluate \
    --model mistral-7b \
    --questions general.json

# Evaluate a thinking model
python run_pipeline.py evaluate \
    --model qwen3-32b-thinking \
    --questions general.json

# Re-extract answers from existing results
python run_pipeline.py extract \
    --results results/mistral-7b_20260403.csv

# Generate figures
python run_pipeline.py visualize \
    --results results/*.csv
```

## Translation Experiment (Seed-X)

Translate questions from Romanian to English using Seed-X-PPO-7B, then
evaluate any model on the English version:

```bash
# Step 1: Translate RO → EN
python run_pipeline.py translate \
    --questions general.json \
    --output-dir results/

# Step 2: Evaluate on the English translation
python run_pipeline.py evaluate \
    --model qwen3-32b-thinking \
    --questions results/general_en.json \
    --lang en

# Or evaluate any model
python run_pipeline.py evaluate \
    --model mistral-7b \
    --questions results/general_en.json \
    --lang en
```

## Thinking Models

Two thinking model configurations are included:

| Key                        | Model                          | Mode           |
|---------------------------|--------------------------------|----------------|
| `qwen3-32b-thinking`     | Qwen/Qwen3-32B                | thinking ON    |
| `qwen3-32b-nothink`      | Qwen/Qwen3-32B                | thinking OFF   |
| `qwen3-next-80b-thinking`| Qwen/Qwen3-Next-80B-A3B-Thinking | thinking ON |
| `qwen3-next-80b-instruct`| Qwen/Qwen3-Next-80B-A3B-Instruct | thinking OFF|

When thinking is enabled, the model generates `<think>…</think>` reasoning
traces before the answer.  The pipeline automatically strips these and extracts
only the final answer letters.  Sampling uses Qwen3's recommended parameters
(temperature=0.6, top_p=0.95, top_k=20).

## Running inside Apptainer

```bash
./run.sh run_pipeline.py evaluate --model mistral-7b --questions general.json
```

## Adding a New Model

Edit `config.py` → `MODEL_REGISTRY`:

```python
"my-model": ModelConfig(
    name="my-model",
    hf_id="org/My-Model-Name",
    tensor_parallel_size=1,
    max_model_len=4096,
),
```
