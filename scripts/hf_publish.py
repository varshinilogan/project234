#!/usr/bin/env python3
"""Publish the trained router and the web app to Hugging Face.

    export HF_TOKEN=hf_...            # a WRITE token from huggingface.co/settings/tokens

    # 1) model weights + auto-filled model card
    python scripts/hf_publish.py model --repo-id bob82843/adaptive-llm-router \
        --github-url https://github.com/varshinilogan/project234 \
        --space-url https://huggingface.co/spaces/bob82843/adaptive-llm-routing

    # 2) the Gradio demo as a free Space (uses the router uploaded in step 1)
    python scripts/hf_publish.py space --repo-id bob82843/adaptive-llm-routing \
        --router-repo bob82843/adaptive-llm-router

    # 3) or a free static Space where the router runs in the browser (static_app/)
    python scripts/hf_publish.py static --repo-id bob82843/adaptive-llm-routing

    python scripts/hf_publish.py model --repo-id ... --dry-run     # only render the card

The model card is filled from results/*.csv, so the numbers in it are the same
ones results.py prints. Publishing is refused if the results are missing.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from routing import config as C  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def render_model_card(repo_id: str, github_url: str, space_url: str, results_dir: Path,
                      artifact_dir: Path) -> str:
    needed = [results_dir / "policy_comparison_test.csv", results_dir / "router_meta.json",
              results_dir / "model_summary.csv", artifact_dir / "config.json"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise SystemExit("Cannot build a model card without real results. Missing:\n  "
                         + "\n  ".join(missing) + "\nRun `python -m routing.train_router` first.")

    meta = json.loads((results_dir / "router_meta.json").read_text())
    cfg = json.loads((artifact_dir / "config.json").read_text())
    names = meta["model_names"]
    ms = pd.read_csv(results_dir / "model_summary.csv")
    ms = ms[ms["scope"] == "all"]
    model_table = md_table(pd.DataFrame({
        "model": ms["model"], "params (B)": ms["params_b"], "served via": ms["provider"],
        "price in/out ($ per 1M tok)": [f"{a} / {b}" for a, b in zip(ms["price_in_per_m"], ms["price_out_per_m"])],
        "price basis": ms["price_basis"]}))

    pol = pd.read_csv(results_dir / "policy_comparison_test.csv")
    large = meta["fallback"]
    keep = pol[pol["policy"].str.startswith(("Always", "Random, same", "Learned", "Oracle"))]
    policy_table = md_table(pd.DataFrame({
        "policy": keep["policy"],
        "accuracy %": (100 * keep["accuracy"]).round(1),
        "95% CI": [("–" if pd.isna(a) else f"[{100 * a:.1f}, {100 * b:.1f}]")
                   for a, b in zip(keep["acc_ci_low"], keep["acc_ci_high"])],
        "Δ vs large (pp)": keep["gap_vs_large_pp"].round(1),
        "cost vs large": keep["cost_rel_large"].round(3),
        f"% sent to {large}": (100 * keep[f"frac_{large}"]).round(1)}))

    r = pol[pol["policy"] == f"Learned router, all {len(names)} models"].iloc[0]
    ok = r["gap_vs_large_pp"] >= -meta["target_gap_pp"] and r["cost_rel_large"] <= meta["target_cost_fraction"]
    verdict = (f"**Target** (within {meta['target_gap_pp']:.0f} pp of always-large at ≤ "
               f"{100 * meta['target_cost_fraction']:.0f}% of its cost): "
               f"**{'met' if ok else 'not met'}** on the test split — the all-model router is "
               f"{r['gap_vs_large_pp']:+.1f} pp at {100 * r['cost_rel_large']:.0f}% of the cost.")

    d = cfg["input_dim"]
    values = {
        "repo_id": repo_id, "github_url": github_url, "space_url": space_url,
        "n_models": str(len(names)), "fallback": large, "n_params": f"{len(names) * (d + 1):,}",
        "model_table": model_table, "policy_table": policy_table, "verdict": verdict,
        "n_train": str(meta["n_train"]), "n_val": str(meta["n_val"]), "n_test": str(meta["n_test"]),
        "n_total": str(meta["n_train"] + meta["n_val"] + meta["n_test"]), "seed": str(meta["seed"]),
        "tau": f"{cfg['threshold']:.2f}", "gap": f"{meta['target_gap_pp']:.0f}",
        "training_info": ", ".join(f"{k}={v}" for k, v in meta["training"].items()
                                   if k in ("weight_decay", "best_epoch", "lr", "optimizer")),
    }
    card = (ROOT / "model_card" / "MODEL_CARD_TEMPLATE.md").read_text()
    for key, value in values.items():
        card = card.replace("{{" + key + "}}", value)
    leftover = re.findall(r"\{\{\w+\}\}", card)
    if leftover:
        raise SystemExit(f"Unfilled placeholders in model card: {leftover}")
    return card


def publish_model(args) -> None:
    card = render_model_card(args.repo_id, args.github_url, args.space_url, C.RESULTS_DIR, C.ARTIFACT_DIR)
    if args.dry_run:
        print(card)
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for f in C.ARTIFACT_DIR.iterdir():
            if f.is_file():
                shutil.copy(f, folder / f.name)
        (folder / "README.md").write_text(card)
        api.upload_folder(folder_path=str(folder), repo_id=args.repo_id, repo_type="model",
                          commit_message="Upload router weights and model card")
    print(f"Uploaded: https://huggingface.co/{args.repo_id}")


def publish_space(args) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copy(ROOT / "app.py", folder / "app.py")
        shutil.copy(ROOT / "requirements-space.txt", folder / "requirements.txt")
        shutil.copytree(ROOT / "routing", folder / "routing",
                        ignore=shutil.ignore_patterns("__pycache__"))
        (folder / "README.md").write_text(
            "---\ntitle: Adaptive LLM Routing\nemoji: 🧭\ncolorFrom: blue\ncolorTo: indigo\n"
            "sdk: gradio\napp_file: app.py\npinned: false\n---\n\n"
            "Routing playground for the COMP 345 Adaptive LLM Routing project.\n")
        shutil.copytree(C.ARTIFACT_DIR, folder / "artifacts" / "router")
        api.upload_folder(folder_path=str(folder), repo_id=args.repo_id, repo_type="space",
                          commit_message="Deploy routing playground")
    if args.router_repo:
        api.add_space_variable(args.repo_id, "ROUTER_REPO", args.router_repo)
    print(f"Deployed: https://huggingface.co/spaces/{args.repo_id}\n"
          "Optional: add GROQ_API_KEY / CLOUDFLARE_* as Space *secrets* so the demo can call models.")


def publish_static(args) -> None:
    """Free option: a static Space that runs the router in the browser (no Python server)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    src = ROOT / "static_app"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for f in src.iterdir():
            if f.is_file():
                shutil.copy(f, folder / f.name)
        (folder / "README.md").write_text(
            "---\ntitle: Adaptive LLM Routing\nemoji: 🧭\ncolorFrom: blue\ncolorTo: indigo\n"
            "sdk: static\npinned: false\n---\n\n"
            "Routing playground for the COMP 345 Adaptive LLM Routing project (runs in your browser).\n")
        api.upload_folder(folder_path=str(folder), repo_id=args.repo_id, repo_type="space",
                          commit_message="Deploy static routing playground")
    print(f"Deployed: https://huggingface.co/spaces/{args.repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("model")
    m.add_argument("--repo-id", required=True)
    m.add_argument("--github-url", default="(https://github.com/varshinilogan/project234)")
    m.add_argument("--space-url", default="(https://huggingface.co/spaces/bob82843/adaptive-llm-routing)")
    m.add_argument("--dry-run", action="store_true")
    m.set_defaults(func=publish_model)
    s = sub.add_parser("space")
    s.add_argument("--repo-id", required=True)
    s.add_argument("--router-repo", default=None)
    s.set_defaults(func=publish_space)
    t = sub.add_parser("static", help="free static Space (router runs in the browser)")
    t.add_argument("--repo-id", required=True)
    t.set_defaults(func=publish_static)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
