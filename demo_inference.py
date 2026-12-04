#!/usr/bin/env python3
"""Quick inference test: show the router making a prediction for example questions.

    python demo_inference.py                                  # built-in examples
    python demo_inference.py --question "Solve x^2-5x+6=0"    # your own question
    python demo_inference.py --router bob82843/adaptive-llm-router   # weights from Hugging Face
    python demo_inference.py --call                           # ALSO send it to the chosen model

Routing needs only the saved router weights plus the frozen MiniLM embedder.
`--call` additionally needs the chosen provider's API key in the environment
(GROQ_API_KEY, CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN) or a GPU for the
local models.
"""
from __future__ import annotations

import argparse
import time

from routing import config as C
from routing.inference import load_router

EXAMPLES = [
    ("math", "What is the value of $1+2+3+\\cdots+100$?"),
    ("math", "Let $f(x)=x^4-4x^3+6x^2-4x+2$. Find the sum of the squares of all real and complex "
             "roots of $f(f(x))=0$."),
    ("mmlu_pro", "Which of the following best describes the primary function of the mitochondria?\n\n"
                 "A. Protein synthesis\nB. ATP production\nC. Lipid storage\nD. DNA replication"),
]


def answer_with(model_key: str, dataset: str, question: str) -> str:
    from routing.providers import get_provider

    spec = C.MODELS[model_key]
    messages = [{"role": "system", "content": C.SYSTEM_PROMPTS[dataset]},
                {"role": "user", "content": question}]
    result = get_provider(spec.provider).generate(spec, messages, C.MAX_COMPLETION_TOKENS,
                                                  C.TEMPERATURE)
    return f"{result.text.strip()}\n[{model_key}: {result.completion_tokens} output tokens, " \
           f"{result.latency_seconds:.2f}s]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--question")
    parser.add_argument("--dataset", choices=["math", "mmlu_pro"], default="math")
    parser.add_argument("--router", default=str(C.ARTIFACT_DIR),
                        help="local folder or Hugging Face repo id")
    parser.add_argument("--threshold", type=float, default=None, help="override tau")
    parser.add_argument("--call", action="store_true", help="send the question to the chosen model")
    args = parser.parse_args()

    bundle = load_router(args.router)
    cases = [(args.dataset, args.question)] if args.question else EXAMPLES
    print(f"Router: {len(bundle.names)} models, threshold tau = "
          f"{bundle.threshold if args.threshold is None else args.threshold:.2f}, "
          f"fallback = {bundle.config['fallback']}\n")

    for dataset, question in cases:
        start = time.perf_counter()
        decision = bundle.route(question, args.threshold)
        ms = 1000 * (time.perf_counter() - start)
        print("=" * 80)
        print(question.strip()[:300])
        print("-" * 80)
        for name in bundle.config["cascade_order"]:
            mark = "  <-- chosen" if name == decision["chosen_model"] else ""
            print(f"  P(correct) {name:<14} {decision['p_correct'][name]:.3f}{mark}")
        print(f"\nRouted to {decision['chosen_model']} in {ms:.0f} ms "
              f"(estimated saving vs always-large: {100 * decision['est_saving_vs_large']:.0f}%)")
        if args.call:
            print("\nModel answer:\n" + answer_with(decision["chosen_model"], dataset, question))
        print()


if __name__ == "__main__":
    main()
