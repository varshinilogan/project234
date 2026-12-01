"""Grade every cached response and write data/labels.csv (one row per question x model).

    python -m routing.labels

Optional data/manual_overrides.csv (columns: question_id, model, correct, note)
records hand-reviewed decisions; the automatic grade is kept in `auto_correct`.
"""
from __future__ import annotations

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from . import config as C
from .collect import build_request, cache_path
from .grading import grade, math_verify_available


def build_labels(questions: pd.DataFrame, responses_dir: Path) -> tuple[pd.DataFrame, list]:
    rows, missing = [], []
    for _, q in questions.iterrows():
        for key, spec in C.MODELS.items():
            path = cache_path(responses_dir, q["question_id"], key, build_request(spec, q))
            if not path.exists():
                missing.append((q["question_id"], key))
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            graded = grade(q["dataset"], q["gold"], record["response_text"],
                           record["finish_reason"])
            usage = record.get("usage") or {}
            tokens_in, tokens_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            rows.append({
                "question_id": q["question_id"], "dataset": q["dataset"],
                "partition": q["partition"], "subject": q["subject"],
                "difficulty": q["difficulty"], "model": key,
                "gold": graded["gold"], "predicted": graded["predicted"],
                "auto_correct": graded["correct"], "correct": graded["correct"],
                "grading_status": graded["grading_status"], "review_note": "",
                "finish_reason": record["finish_reason"],
                "input_tokens": tokens_in, "output_tokens": tokens_out,
                "latency_seconds": record["latency_seconds"],
                "latency_kind": record.get("latency_kind", "per_request"),
                "est_cost_usd": spec.cost(tokens_in, tokens_out),
            })
    return pd.DataFrame(rows), missing


def apply_overrides(labels: pd.DataFrame, path: Path) -> pd.DataFrame:
    if not path.exists():
        return labels
    overrides = pd.read_csv(path)
    for _, o in overrides.iterrows():
        mask = (labels["question_id"] == o["question_id"]) & (labels["model"] == o["model"])
        if mask.sum() != 1:
            print(f"WARNING: override for {o['question_id']}/{o['model']} matched {mask.sum()} rows")
            continue
        labels.loc[mask, "correct"] = bool(o["correct"])
        labels.loc[mask, "review_note"] = str(o.get("note", ""))
    print(f"Applied {len(overrides)} manual overrides.")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=str(C.QUESTIONS_PATH))
    parser.add_argument("--responses-dir", default=str(C.RESPONSES_DIR))
    parser.add_argument("--allow-fallback-grader", action="store_true",
                        help="grade MATH without Math-Verify (normalised string match only)")
    args = parser.parse_args()

    if not math_verify_available() and not args.allow_fallback_grader:
        raise SystemExit("math-verify is not installed (pip install 'math-verify[antlr4_13_2]'). "
                         "Use --allow-fallback-grader only for smoke tests.")

    questions = pd.read_json(args.questions, lines=True)
    labels, missing = build_labels(questions, Path(args.responses_dir))
    labels = apply_overrides(labels, C.OVERRIDES_PATH)
    if missing:
        print(f"WARNING: {len(missing)} responses missing, e.g. {missing[:3]}. "
              "Questions without all models are dropped at training time.")

    labels.to_csv(C.LABELS_PATH, index=False)
    try:
        grader = f"math-verify=={version('math-verify')}"
    except PackageNotFoundError:
        grader = "math-verify NOT installed (fallback grader)"
    (C.DATA_DIR / "grader_version.txt").write_text(grader + "\n")

    print(f"Wrote {len(labels)} rows to {C.LABELS_PATH}  [{grader}]")
    print(labels.groupby(["model", "grading_status"]).size().to_string())


if __name__ == "__main__":
    main()
