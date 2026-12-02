"""Central configuration: models, prices, datasets, seeds, paths.

Everything that affects an experimental result lives here so that the
numbers printed by results.py can be traced back to a single file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ARTIFACT_DIR = ROOT / "artifacts" / "router"
PILOT_DIR = ROOT / "experiment_results" / "midterm_pilot"
# Raw API responses can be large; allow them to live outside the repo (e.g. Drive).
RESPONSES_DIR = Path(os.environ.get("ROUTING_RESPONSES_DIR", ROOT / "responses"))

QUESTIONS_PATH = DATA_DIR / "questions.jsonl"
LABELS_PATH = DATA_DIR / "labels.csv"
OVERRIDES_PATH = DATA_DIR / "manual_overrides.csv"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
EMBEDDING_META_PATH = DATA_DIR / "embedding_meta.csv"

# ------------------------------------------------------------ global settings
SEED = 345
TEMPERATURE = 0.0
MAX_COMPLETION_TOKENS = 2048  # same budget for every model

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# ASSUMPTION: hosted price for an embedding model <=150M parameters
# (Cloudflare Workers AI tier, $0.008 per million input tokens).
EMBEDDING_PRICE_PER_M_TOKENS = 0.008

# Project target from the proposal / midterm report.
TARGET_ACCURACY_GAP_PP = 3.0     # stay within 3 percentage points of always-large
TARGET_COST_FRACTION = 0.75      # use at most 75% of always-large estimated cost

# ------------------------------------------------------------------- models
# Prices are USD per million tokens (input, output).
#  * Groq gpt-oss prices are published rates.
#  * The three locally run models have no per-token price. We ASSUME a hosted price
#    equal to Cloudflare's last published Llama-3.2-1B rate scaled linearly by
#    parameter count (Llama-3.2-1B itself uses that rate unscaled). Change `_REF_*` or the specs below if you prefer another assumption.
_REF_PRICE_IN, _REF_PRICE_OUT, _REF_PARAMS_B = 0.027, 0.201, 1.24


def _scaled_price(params_b: float) -> tuple[float, float]:
    factor = params_b / _REF_PARAMS_B
    return round(_REF_PRICE_IN * factor, 5), round(_REF_PRICE_OUT * factor, 5)


@dataclass(frozen=True)
class ModelSpec:
    key: str            # short name used in files and tables
    api_id: str         # identifier the provider expects
    provider: str       # groq | cloudflare | hf_local | hf_inference
    params_b: float     # approximate parameter count, billions
    price_in: float     # USD / 1M input tokens
    price_out: float    # USD / 1M output tokens
    price_basis: str    # "published" or "assumed"

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1e6


MODELS: dict[str, ModelSpec] = {
    # < 500M parameters
    "smollm2-360m": ModelSpec(
        "smollm2-360m", "HuggingFaceTB/SmolLM2-360M-Instruct", "hf_local",
        0.36, *_scaled_price(0.36), "assumed (scaled from llama-3.2-1b by params)"),
    # ~ 500M parameters
    "qwen2.5-0.5b": ModelSpec(
        "qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "hf_local",
        0.49, *_scaled_price(0.49), "assumed (scaled from llama-3.2-1b by params)"),
    # ~ 1B parameters
    # ~1-1.5B parameters. Cloudflare retired its hosted Llama-3.2-1B on 2026-11-20 and Meta's Llama
    # weights are gated, so we use the ungated Apache-2.0 Qwen2.5-1.5B-Instruct (1.54B, 32k context).
    "qwen2.5-1.5b": ModelSpec(
        "qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "hf_local",
        1.54, *_scaled_price(1.54), "assumed (scaled from llama-3.2-1b by params)"),
    # Midterm models
    "gpt-oss-20b": ModelSpec(
        "gpt-oss-20b", "openai/gpt-oss-20b", "groq",
        21.0, 0.075, 0.30, "published (Groq)"),
    "gpt-oss-120b": ModelSpec(
        "gpt-oss-120b", "openai/gpt-oss-120b", "groq",
        117.0, 0.15, 0.60, "published (Groq)"),
}
MODEL_KEYS = list(MODELS)

SMALL_MODEL = "gpt-oss-20b"      # the two-model comparison from the midterm
LARGE_MODEL = "gpt-oss-120b"     # also the always-correct-ish fallback

# ----------------------------------------------------------------- datasets
# Same source the midterm pilot loaded. If it is ever removed from the Hub, point this at another
# MATH mirror that has one config per subject (problem / level / type / solution columns).
MATH_HF_IDS = ["EleutherAI/hendrycks_math"]
MATH_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]
MATH_LEVELS = ["Level 3", "Level 4", "Level 5"]  # the pilot showed Levels 1-2 are saturated
MATH_SOURCE_SPLITS = ["train", "test"]            # pooled, then re-split by us
MMLU_PRO_HF_ID = "TIGER-Lab/MMLU-Pro"

N_MATH = 400
N_MMLU_PRO = 400
PARTITIONS = ("router_train", "router_validation", "router_test")
PARTITION_FRACTIONS = (0.6, 0.2, 0.2)

# ------------------------------------------------------------------ prompts
# The MATH prompt is identical to the one used in the midterm pilot.
SYSTEM_PROMPTS = {
    "math": (
        "Solve the mathematics problem. "
        "Give a concise explanation and put your final answer "
        "inside LaTeX \\boxed{...}."
    ),
    "mmlu_pro": (
        "Answer the multiple-choice question. "
        "Give a concise explanation, then finish with a final line of the "
        "form 'Answer: X' where X is the single letter of the correct option."
    ),
}

# Polite minimum spacing (seconds) between calls, per provider.
MIN_INTERVAL_SECONDS = {"groq": 3.0, "cloudflare": 1.0, "hf_inference": 1.0, "hf_local": 0.0}
LOCAL_BATCH_SIZE = 16
