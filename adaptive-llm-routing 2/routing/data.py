"""Build the evaluation set: harder MATH (Levels 3-5, all 7 subjects) + MMLU-Pro.

Usage:
    python -m routing.data --n-math 400 --n-mmlu 400

Output:
    data/questions.jsonl   one row per question, with a fixed router split
    data/manifest.json     provenance (seed, counts, dataset ids, versions)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C

LETTERS = "ABCDEFGHIJ"


def stratified_sample(df: pd.DataFrame, by: str, n: int, seed: int) -> pd.DataFrame:
    """Round-robin over strata so every subject/category is represented evenly."""
    rng = np.random.default_rng(seed)
    queues = {
        key: list(rng.permutation(group.index.to_numpy()))
        for key, group in df.groupby(by, sort=True)
    }
    picked: list = []
    while len(picked) < n and any(queues.values()):
        for key in sorted(queues):
            if queues[key] and len(picked) < n:
                picked.append(queues[key].pop())
    return df.loc[picked]


def assign_partitions(df: pd.DataFrame, seed: int) -> pd.Series:
    """60/20/20 train/validation/test split, done separately inside each dataset."""
    rng = np.random.default_rng(seed)
    out = pd.Series(index=df.index, dtype=object)
    for _, group in df.groupby("dataset", sort=True):
        order = rng.permutation(group.index.to_numpy())
        m = len(order)
        cut1 = int(round(C.PARTITION_FRACTIONS[0] * m))
        cut2 = int(round((C.PARTITION_FRACTIONS[0] + C.PARTITION_FRACTIONS[1]) * m))
        out.loc[order[:cut1]] = C.PARTITIONS[0]
        out.loc[order[cut1:cut2]] = C.PARTITIONS[1]
        out.loc[order[cut2:]] = C.PARTITIONS[2]
    return out


def format_mcq_prompt(question: str, options: list[str]) -> str:
    lines = [question.strip(), ""]
    for letter, option in zip(LETTERS, options):
        if option != "N/A":  # some MMLU-Pro items have fewer than 10 options
            lines.append(f"{letter}. {option}")
    return "\n".join(lines)


def load_math() -> pd.DataFrame:
    from datasets import load_dataset

    last_error = None
    for hf_id in C.MATH_HF_IDS:
        try:
            frames = []
            for subject in C.MATH_SUBJECTS:
                for split in C.MATH_SOURCE_SPLITS:
                    part = load_dataset(hf_id, subject, split=split).to_pandas()
                    part["subject"] = subject
                    part["source_split"] = split
                    part["source_index"] = np.arange(len(part))
                    frames.append(part)
            df = pd.concat(frames, ignore_index=True)
            break
        except Exception as error:  # dataset moved / removed: try the next mirror
            last_error = error
            print(f"Could not load {hf_id}: {error!r}")
    else:
        raise RuntimeError("No MATH source could be loaded") from last_error

    df = df[df["level"].isin(C.MATH_LEVELS)].reset_index(drop=True)
    return pd.DataFrame({
        "question_id": [
            f"math_{s}_{sp}_{i}"
            for s, sp, i in zip(df["subject"], df["source_split"], df["source_index"])
        ],
        "dataset": "math",
        "subject": df["subject"],
        "difficulty": df["level"],
        "problem": df["problem"],
        "prompt": df["problem"],
        "gold": df["solution"],  # grader extracts the final \boxed{} answer
        "source": hf_id,
    })


def load_mmlu_pro() -> pd.DataFrame:
    from datasets import load_dataset

    df = load_dataset(C.MMLU_PRO_HF_ID, split="test").to_pandas()
    return pd.DataFrame({
        "question_id": [f"mmlupro_{c}_{q}" for c, q in zip(df["category"], df["question_id"])],
        "dataset": "mmlu_pro",
        "subject": df["category"],
        "difficulty": "",
        "problem": df["question"],  # the router embeds the stem only
        "prompt": [format_mcq_prompt(q, list(o)) for q, o in zip(df["question"], df["options"])],
        "gold": df["answer"],       # a letter A-J
        "source": C.MMLU_PRO_HF_ID,
    })


def build_dataset(n_math: int, n_mmlu: int, seed: int) -> pd.DataFrame:
    math = stratified_sample(load_math(), "subject", n_math, seed)
    mmlu = stratified_sample(load_mmlu_pro(), "subject", n_mmlu, seed + 1)
    df = pd.concat([math, mmlu], ignore_index=True)
    assert df["question_id"].is_unique
    df.insert(1, "partition", assign_partitions(df, seed + 2).to_numpy())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-math", type=int, default=C.N_MATH)
    parser.add_argument("--n-mmlu", type=int, default=C.N_MMLU_PRO)
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()

    df = build_dataset(args.n_math, args.n_mmlu, args.seed)
    C.DATA_DIR.mkdir(exist_ok=True)
    df.to_json(C.QUESTIONS_PATH, orient="records", lines=True)

    import datasets

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "n_math": args.n_math,
        "n_mmlu_pro": args.n_mmlu,
        "math_levels": C.MATH_LEVELS,
        "math_subjects": C.MATH_SUBJECTS,
        "sources": sorted(df["source"].unique().tolist()),
        "datasets_version": datasets.__version__,
        "partition_counts": df.groupby(["dataset", "partition"]).size().rename("n").reset_index()
                              .to_dict("records"),
    }
    (C.DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(df.groupby(["dataset", "partition"]).size().unstack())
    print(f"Wrote {len(df)} questions to {C.QUESTIONS_PATH}")


if __name__ == "__main__":
    main()
