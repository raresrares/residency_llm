"""
prompts.py — Build prompts for the exam and for answer extraction.

All prompt logic lives here so the rest of the codebase never touches raw
strings.
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Exam prompt (Romanian biomedical MCQ)
# ---------------------------------------------------------------------------
def build_exam_prompt(
    question_data: dict[str, Any],
    lang: str = "ro",
) -> str:
    """
    Return the full prompt text for a single exam question.

    Parameters
    ----------
    question_data : dict
        Must contain keys: ``question``, ``answers`` (list of
        ``{"letter": ..., "text": ...}``), and ``correct_answers``
        (list of letters — used only to decide single-vs-multi instruction).
    lang : str
        ``"ro"`` for Romanian prompt (default), ``"en"`` for English.
    """
    num_correct = len(question_data["correct_answers"])

    if lang == "en":
        return _build_exam_prompt_en(question_data, num_correct)
    return _build_exam_prompt_ro(question_data, num_correct)


def _build_exam_prompt_ro(question_data: dict[str, Any], num_correct: int) -> str:
    system = (
        "Ești un asistent de inteligență artificială cu cunoștințe avansate, "
        "specializat în științe biomedicale. Sarcina ta este să răspunzi cu "
        "precizie la întrebări cu variante multiple de răspuns, pe baza "
        "opțiunilor oferite. "
    )

    if num_correct == 1:
        instruction = (
            "Întrebarea are doar un singur răspuns corect. Selectează "
            "răspunsul corect introducând doar litera corespunzătoare "
            "alegerii tale (A, B, C, D sau E). Generează doar litera ca "
            "majusculă."
        )
    else:
        instruction = (
            "Întrebarea poate avea două, trei sau patru răspunsuri corecte. "
            "Selectează răspunsurile corecte introducând doar literele "
            "corespunzătoare alegerii tale (A, B, C, D sau E). Generează "
            "doar litera ca majusculă. În cazul în care sunt mai multe "
            "litere corecte, generează literele ca majuscule despărțite de "
            "virgulă."
        )

    choices = "\n".join(
        f"{a['letter']}. {a['text']}" for a in question_data["answers"]
    )

    return (
        f"{system}{instruction}\n"
        f"\nÎntrebare: {question_data['question']}\n"
        f"{choices}\n"
        f"\nRăspuns:"
    )


def _build_exam_prompt_en(question_data: dict[str, Any], num_correct: int) -> str:
    system = (
        "You are an AI assistant with advanced knowledge, specialized in "
        "medical sciences. Your task is to accurately answer multiple-"
        "choice questions based on the given options. "
    )

    if num_correct == 1:
        instruction = (
            "The question has only one correct answer. Select the correct "
            "answer by entering only the corresponding letter (A, B, C, D, "
            "or E). Output only the uppercase letter."
        )
    else:
        instruction = (
            "The question may have two, three, or four correct answers. "
            "Select the correct answers by entering only the corresponding "
            "letters (A, B, C, D, or E). Output only uppercase letters. "
            "If there are multiple correct letters, output them separated "
            "by commas."
        )

    choices = "\n".join(
        f"{a['letter']}. {a['text']}" for a in question_data["answers"]
    )

    return (
        f"{system}{instruction}\n"
        f"\nQuestion: {question_data['question']}\n"
        f"{choices}\n"
        f"\nAnswer:"
    )


# ---------------------------------------------------------------------------
# Answer-extraction prompt (used by the secondary LLM)
# ---------------------------------------------------------------------------
def build_extraction_prompt(
    raw_response: str,
    question_data: dict[str, Any],
) -> str:
    num_correct = len(question_data["correct_answers"])

    if num_correct == 1:
        instruction = (
            "Extract ONLY the single letter (A, B, C, D, or E) that "
            "represents the answer."
        )
    else:
        instruction = (
            f"Extract ONLY the {num_correct} letters (from A, B, C, D, E) "
            "that represent the answers, separated by commas."
        )

    return (
        "You are an answer extraction assistant. Your task is to read a "
        "model's response to a medical question and extract ONLY the "
        "answer letter(s).\n\n"
        f"Question: {question_data['question'][:200]}...\n\n"
        f"Model's Response:\n{raw_response}\n\n"
        f"{instruction}\n\n"
        "Output ONLY the letter(s), nothing else. Examples:\n"
        "- For single answer: D\n"
        "- For multiple answers: A, C, E\n\n"
        "Answer letters:"
    )
