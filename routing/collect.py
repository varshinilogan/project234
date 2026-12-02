"""Collect model responses for every (question, model) pair. Resumable.

Each response is cached as one JSON file whose name contains a hash of the
exact request, so re-running skips finished work and a changed prompt or
setting never silently reuses stale answers.

    python -m routing.collect --models gpt-oss-20b,gpt-oss-120b      # Groq
    python -m routing.collect --models smollm2-360m,qwen2.5-0.5b,qwen2.5-1.5b   # local GPU
    python -m routing.collect --dry-run                              # just count
"""
from __future__ import annotations

import argparse
import hashlib
import random
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config as C
from .providers import ProviderError, RateLimited, TransientError, get_provider


class StopCollection(Exception):
    """Raised when retries are exhausted; completed work is already on disk."""


def build_request(spec: C.ModelSpec, row) -> dict:
    return {
        "model": spec.api_id,
        "messages": [
            {"role": "system", "content": C.SYSTEM_PROMPTS[row["dataset"]]},
            {"role": "user", "content": row["prompt"]},
        ],
        "temperature": C.TEMPERATURE,
        "max_completion_tokens": C.MAX_COMPLETION_TOKENS,
    }


def request_hash(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]


def cache_path(responses_dir: Path, question_id: str, model_key: str, request: dict) -> Path:
    return Path(responses_dir) / f"{question_id}_{model_key}_{request_hash(request)}.json"


def _save(path: Path, row, spec, request, result) -> None:
    record = {
        "question_id": row["question_id"],
        "partition": row["partition"],
        "dataset": row["dataset"],
        "model_key": spec.key,
        "requested_model": spec.api_id,
        "returned_model": result.returned_model,
        "request": request,
        "response_text": result.text,
        "finish_reason": result.finish_reason,
        "usage": {"prompt_tokens": result.prompt_tokens,
                  "completion_tokens": result.completion_tokens},
        "latency_seconds": result.latency_seconds,
        "latency_kind": result.latency_kind,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_response": result.raw,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)  # atomic: a crash never leaves a half-written response


def _with_backoff(call, max_attempts: int = 6):
    for attempt in range(max_attempts):
        try:
            return call()
        except RateLimited as error:
            wait = error.retry_after or min(300, 10 * 2 ** attempt)
            print(f"  rate limited; waiting {wait:.0f}s (attempt {attempt + 1}/{max_attempts})")
            if error.message and (attempt == 0 or wait > 60):
                print(f"    reason: {error.message[:300]}")  # says TPM (per minute) vs TPD (per day)
            time.sleep(wait + 1)
        except TransientError as error:
            wait = min(120, 5 * 2 ** attempt)
            print(f"  transient error ({error}); waiting {wait}s")
            time.sleep(wait)
    raise StopCollection("Retries exhausted (daily quota?). Re-run later to resume.")


def collect_model(spec: C.ModelSpec, questions: pd.DataFrame, responses_dir: Path,
                  limit: int | None, dry_run: bool, first: int | None = None,
                  shuffle: bool = False) -> None:
    if first:  # restrict every model to the same first N questions of the file
        questions = questions.head(first)
    pending = []
    for _, row in questions.iterrows():
        request = build_request(spec, row)
        path = cache_path(responses_dir, row["question_id"], spec.key, request)
        if not path.exists():
            pending.append((row, request, path))
    done = len(questions) - len(pending)
    print(f"[{spec.key}] {done} cached, {len(pending)} pending ({spec.provider})")
    if dry_run or not pending:
        return
    if shuffle:  # off by default: all models must work through the SAME questions in the same order
        random.Random(C.SEED).shuffle(pending)
    if limit:
        pending = pending[:limit]

    provider = get_provider(spec.provider)
    interval = C.MIN_INTERVAL_SECONDS.get(spec.provider, 0.0)

    if provider.supports_batch:
        pending.sort(key=lambda item: len(item[0]["prompt"]))  # similar lengths -> less padding
        size = provider.batch_size
        for i in range(0, len(pending), size):
            chunk = pending[i:i + size]
            results = _with_backoff(lambda: provider.generate_batch(
                spec, [req["messages"] for _, req, _ in chunk],
                C.MAX_COMPLETION_TOKENS, C.TEMPERATURE))
            for (row, request, path), result in zip(chunk, results):
                _save(path, row, spec, request, result)
            print(f"  saved {min(i + size, len(pending))}/{len(pending)}")
    else:
        for n, (row, request, path) in enumerate(pending, 1):
            result = _with_backoff(lambda: provider.generate(
                spec, request["messages"], C.MAX_COMPLETION_TOKENS, C.TEMPERATURE))
            _save(path, row, spec, request, result)
            note = "  (hit token limit)" if result.finish_reason == "length" else ""
            print(f"  {n}/{len(pending)} {row['question_id']} "
                  f"{result.latency_seconds:.2f}s{note}")
            time.sleep(interval)  # polite spacing; the deliberate pause is not counted as latency


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="all", help="comma-separated keys or 'all'")
    parser.add_argument("--questions", default=str(C.QUESTIONS_PATH))
    parser.add_argument("--responses-dir", default=str(C.RESPONSES_DIR))
    parser.add_argument("--limit", type=int, default=None, help="max NEW requests per model")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--first", type=int, default=None,
                        help="only the first N questions of the file, for EVERY model (use the same N each time)")
    parser.add_argument("--shuffle", action="store_true", help="random order (models then see different questions first)")
    args = parser.parse_args()

    questions = pd.read_json(args.questions, lines=True)
    keys = C.MODEL_KEYS if args.models == "all" else [k.strip() for k in args.models.split(",")]
    unknown = [k for k in keys if k not in C.MODELS]
    if unknown:
        raise SystemExit(f"Unknown model key(s): {unknown}. Choose from {C.MODEL_KEYS}")

    try:
        for key in keys:
            collect_model(C.MODELS[key], questions, Path(args.responses_dir),
                          args.limit, args.dry_run, args.first, args.shuffle)
    except (StopCollection, ProviderError) as error:
        raise SystemExit(f"\nStopped: {error}\nCompleted responses are saved; re-run to resume.")
    print("Collection pass finished.")


if __name__ == "__main__":
    main()
