#!/usr/bin/env python3
"""
run_pipeline.py — CLI entry point for the Romanian Medical Exam evaluation.

Usage examples
--------------
    # List available models
    python run_pipeline.py models

    # Evaluate a model (Romanian prompt, default)
    python run_pipeline.py evaluate --model mistral-7b --questions general.json

    # Evaluate on translated English questions
    python run_pipeline.py evaluate --model qwen3-32b-thinking \
        --questions results/general_en.json --lang en

    # Translate questions RO→EN with Seed-X
    python run_pipeline.py translate --questions general.json --output-dir results/

    # Re-extract answers from an existing CSV
    python run_pipeline.py extract --results results/file.csv --extractor-model llama-3-8b

    # Generate article figures
    python run_pipeline.py visualize --results file1.csv file2.csv

    # Full pipeline: evaluate → extract → visualize
    python run_pipeline.py all --model mistral-7b --questions general.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from config import MODEL_REGISTRY


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_models(args: argparse.Namespace) -> None:
    """List every model in the registry."""
    print(f"{'Key':<30} {'HuggingFace ID':<52} TP  MaxLen  Thinking")
    print("-" * 115)
    for key, cfg in sorted(MODEL_REGISTRY.items()):
        ml = cfg.max_model_len or "auto"
        th = {True: "yes", False: "no", None: "-"}.get(cfg.enable_thinking, "-")
        print(f"{key:<30} {cfg.hf_id:<52} {cfg.tensor_parallel_size}   {str(ml):<7} {th}")


def cmd_evaluate(args: argparse.Namespace) -> Path:
    """Run evaluation and return the CSV path."""
    from evaluate import evaluate

    evaluate(
        model_name=args.model,
        questions_path=args.questions,
        output_dir=args.output_dir,
        lang=args.lang,
        structured=args.structured,
    )
    csvs = sorted(Path(args.output_dir).glob(f"results_{args.model}_*.csv"))
    return csvs[-1] if csvs else Path(args.output_dir)


def cmd_translate(args: argparse.Namespace) -> None:
    """Translate questions RO→EN using Seed-X."""
    from translate_experiment import translate_questions

    translate_questions(
        questions_path=args.questions,
        output_dir=args.output_dir,
        translator_model=args.translator_model,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
    )


def cmd_extract(args: argparse.Namespace) -> None:
    """Re-extract answers from an existing results CSV."""
    from extract_answers import reprocess_csv

    input_path = Path(args.results)
    output_path = input_path.with_name(input_path.stem + "_fixed.csv")
    if args.output:
        output_path = Path(args.output)

    reprocess_csv(
        csv_path=input_path,
        output_path=output_path,
        extractor_model_name=args.extractor_model,
    )


def cmd_visualize(args: argparse.Namespace) -> None:
    """Generate all article figures."""
    from visualize import generate_all_figures

    files = args.results
    if len(files) == 1:
        csv_files = files[0]
    else:
        csv_files = {}
        for f in files:
            stem = Path(f).stem
            parts = stem.split("_")
            name = "_".join(parts[1:-1]) if len(parts) >= 3 else stem
            csv_files[name] = f

    generate_all_figures(csv_files, output_dir=args.output_dir)


def cmd_all(args: argparse.Namespace) -> None:
    """Full pipeline: evaluate → (optional extract) → visualize."""
    from evaluate import evaluate
    from visualize import generate_all_figures

    evaluate(
        model_name=args.model,
        questions_path=args.questions,
        output_dir=args.output_dir,
        lang=args.lang,
        structured=args.structured,
    )

    csvs = sorted(Path(args.output_dir).glob(f"results_{args.model}_*.csv"))
    if not csvs:
        print("[pipeline] No result CSV found — skipping visualize.")
        return
    csv_path = csvs[-1]

    if args.extractor_model:
        from extract_answers import reprocess_csv

        fixed_path = csv_path.with_name(csv_path.stem + "_fixed.csv")
        reprocess_csv(csv_path, fixed_path, args.extractor_model)
        csv_path = fixed_path

    generate_all_figures(str(csv_path), output_dir=args.figure_dir or "article_figures")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Romanian Medical Exam — LLM Evaluation Pipeline (vLLM)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # models
    sub.add_parser("models", help="List available models")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a model on exam questions")
    p_eval.add_argument("--model", required=True, help="Model key from registry")
    p_eval.add_argument("--questions", required=True, help="Path to questions JSON")
    p_eval.add_argument("--output-dir", default="results", help="Output directory")
    p_eval.add_argument("--lang", default="ro", choices=["ro", "en"],
                        help="Prompt language: 'ro' (default) or 'en' for translated questions")
    p_eval.add_argument("--structured", action="store_true",
                        help="Use JSON structured output (guided decoding)")

    # translate
    p_tr = sub.add_parser("translate", help="Translate questions RO→EN with Seed-X")
    p_tr.add_argument("--questions", required=True, help="Path to Romanian questions JSON")
    p_tr.add_argument("--output-dir", default="results", help="Output directory")
    p_tr.add_argument("--translator-model", default="seed-x-ppo-7b",
                      help="Translation model key (default: seed-x-ppo-7b)")
    p_tr.add_argument("--src-lang", default="ro", help="Source language code")
    p_tr.add_argument("--tgt-lang", default="en", help="Target language code")

    # extract
    p_ext = sub.add_parser("extract", help="Re-extract answers from raw responses")
    p_ext.add_argument("--results", required=True, help="Path to results CSV")
    p_ext.add_argument("--extractor-model", default="llama-3-8b", help="Model for extraction")
    p_ext.add_argument("--output", default=None, help="Output CSV path")

    # visualize
    p_viz = sub.add_parser("visualize", help="Generate article figures")
    p_viz.add_argument("--results", nargs="+", required=True, help="One or more result CSVs")
    p_viz.add_argument("--output-dir", default="article_figures", help="Figure output dir")

    # all
    p_all = sub.add_parser("all", help="Full pipeline: evaluate → extract → visualize")
    p_all.add_argument("--model", required=True, help="Model key from registry")
    p_all.add_argument("--questions", required=True, help="Path to questions JSON")
    p_all.add_argument("--output-dir", default="results", help="Results output dir")
    p_all.add_argument("--lang", default="ro", choices=["ro", "en"],
                        help="Prompt language")
    p_all.add_argument("--structured", action="store_true",
                        help="Use JSON structured output (guided decoding)")
    p_all.add_argument("--extractor-model", default=None,
                       help="If set, re-extract answers with this model")
    p_all.add_argument("--figure-dir", default="article_figures", help="Figure output dir")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "models": cmd_models,
        "evaluate": cmd_evaluate,
        "translate": cmd_translate,
        "extract": cmd_extract,
        "visualize": cmd_visualize,
        "all": cmd_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
