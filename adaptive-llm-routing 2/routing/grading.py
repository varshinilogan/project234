"""Answer extraction and grading for MATH (boxed answers) and MMLU-Pro (letters).

MATH grading keeps the midterm pipeline: extract the last \\boxed{...}, then
compare with Math-Verify. Because the final set is too large to review every
mismatch by hand, two things are added: a normalised string match as a second
chance, and an optional data/manual_overrides.csv for reviewed cases.
"""
from __future__ import annotations

import re
from typing import Optional

_MV = None  # (parse, verify, LatexExtractionConfig) or False if unavailable


def _math_verify():
    global _MV
    if _MV is None:
        try:
            from math_verify import LatexExtractionConfig, parse, verify
            _MV = (parse, verify, LatexExtractionConfig)
        except ImportError:
            _MV = False
    return _MV


def math_verify_available() -> bool:
    return bool(_math_verify())


def extract_last_boxed(text: str) -> Optional[str]:
    """Contents of the last complete \\boxed{...} (brace-aware)."""
    matches = list(re.finditer(r"\\boxed\s*\{", text or ""))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for i in range(start, len(text)):
        backslashes = 0
        j = i - 1
        while j >= 0 and text[j] == "\\":
            backslashes += 1
            j -= 1
        if backslashes % 2:  # escaped brace such as \{ or \}
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return None


def normalize_answer(answer: str) -> str:
    s = answer.strip()
    s = re.sub(r"\\(?:left|right)(?![a-zA-Z])", "", s)
    for token in ("\\!", "\\,", "\\;", "\\:", "\\ ", "\\$"):
        s = s.replace(token, "")
    s = s.replace("$", "").replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\\(?:text|mbox|mathrm)\{\s*([^{}]*)\}", r"\1", s)
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("%", "")
    s = s.rstrip(".")
    return re.sub(r"\s+", "", s)


def grade_math(gold_solution: str, response: str, finish_reason: str) -> dict:
    gold = extract_last_boxed(gold_solution)
    predicted = extract_last_boxed(response)
    result = {"gold": gold, "predicted": predicted, "correct": False, "grading_status": ""}

    if gold is None:
        result["grading_status"] = "gold_missing"
        return result
    if predicted is None:
        result["grading_status"] = (
            "truncated_no_answer" if finish_reason == "length" else "missing_boxed_answer"
        )
        return result

    if normalize_answer(gold) == normalize_answer(predicted):
        result.update(correct=True, grading_status="matched_normalized")
        return result

    mv = _math_verify()
    if not mv:
        result["grading_status"] = "mismatch_no_math_verify"
        return result
    parse, verify, LatexExtractionConfig = mv
    try:
        gold_parsed = parse(f"${gold}$", extraction_config=[LatexExtractionConfig()],
                            fallback_mode="no_fallback")
        pred_parsed = parse(f"${predicted}$", extraction_config=[LatexExtractionConfig()],
                            fallback_mode="no_fallback")
        if not gold_parsed or not pred_parsed:
            result["grading_status"] = "parse_failed"
        elif verify(gold_parsed, pred_parsed):
            result.update(correct=True, grading_status="matched")
        else:
            result["grading_status"] = "mismatch"
    except Exception as error:  # Math-Verify can time out or raise on odd LaTeX
        result["grading_status"] = f"grader_error:{type(error).__name__}"
    return result


_LETTER = r"([A-J])"
_MCQ_PATTERNS = [
    re.compile(r"answer\s*(?:is|:|=|-)?\s*[\*\(\[]*\s*" + _LETTER + r"(?![A-Za-z])", re.I),
    re.compile(r"\\boxed\s*\{\s*\\?(?:text\{)?\(?" + _LETTER + r"\)?\}?\s*\}"),
]


def extract_choice_letter(text: str) -> Optional[str]:
    """Last explicit final-answer letter. Patterns are tried in priority order."""
    for pattern in _MCQ_PATTERNS:
        found = pattern.findall(text or "")
        if found:
            return found[-1].upper()
    return None


def grade_mcq(gold_letter: str, response: str, finish_reason: str) -> dict:
    predicted = extract_choice_letter(response)
    result = {"gold": gold_letter, "predicted": predicted, "correct": False, "grading_status": ""}
    if predicted is None:
        result["grading_status"] = (
            "truncated_no_answer" if finish_reason == "length" else "missing_final_answer"
        )
    else:
        result["correct"] = predicted == gold_letter.strip().upper()
        result["grading_status"] = "matched" if result["correct"] else "mismatch"
    return result


def grade(dataset: str, gold: str, response: str, finish_reason: str) -> dict:
    if dataset == "math":
        return grade_math(gold, response, finish_reason)
    if dataset == "mmlu_pro":
        return grade_mcq(gold, response, finish_reason)
    raise ValueError(f"Unknown dataset: {dataset}")
