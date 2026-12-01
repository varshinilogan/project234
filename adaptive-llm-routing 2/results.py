#!/usr/bin/env python3
"""Print the core numerical results of the Adaptive LLM Routing project.

    python results.py               # print all headline tables from results/*.csv
    python results.py --recompute   # also re-derive the policy table from raw
                                    # per-question predictions and check it matches

Needs only numpy and pandas. Every number printed here is read from a CSV
written by `python -m routing.train_router` (full experiment) or from the
midterm pilot files in experiment_results/midterm_pilot/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PILOT = ROOT / "experiment_results" / "midterm_pilot"
sys.path.insert(0, str(ROOT))

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 60)


def banner(text: str) -> None:
    print("\n" + "=" * 100 + f"\n{text}\n" + "=" * 100)


def show(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}\n" + "-" * len(title))
    print(df.to_string(index=False))


def pct(x, digits=1):
    return "-" if pd.isna(x) else f"{100 * x:.{digits}f}"


def money(x):
    return "-" if pd.isna(x) else f"${x:.6f}"


# ------------------------------------------------------------ pilot fallback
def print_pilot() -> None:
    banner("MIDTERM PILOT RESULTS (50 MATH algebra questions, gpt-oss-20b vs gpt-oss-120b)")
    cost = pd.read_csv(PILOT / "baseline_cost_summary.csv")
    show("Per-model baseline", pd.DataFrame({
        "model": cost["model"], "questions": cost["questions"],
        "accuracy_%": cost["accuracy_percent"].round(1),
        "mean_in_tokens": cost["mean_input_tokens"].round(1),
        "mean_out_tokens": cost["mean_output_tokens"].round(1),
        "mean_latency_s": cost["mean_latency_seconds"].round(3),
        "total_est_cost_usd": cost["total_estimated_cost_usd"].map(money)}))
    show("Agreement between the two models", pd.read_csv(PILOT / "baseline_summary.csv"))
    small, large = cost.set_index("model").loc["small"], cost.set_index("model").loc["large"]
    print(f"\nAlways-small estimated cost saving vs always-large: "
          f"{100 * (1 - small['mean_estimated_cost_usd'] / large['mean_estimated_cost_usd']):.1f}%")


# ------------------------------------------------------------ main sections
def print_full() -> None:
    meta = json.loads((RESULTS / "router_meta.json").read_text())
    names = meta["model_names"]
    large = meta["fallback"]

    banner("ADAPTIVE LLM ROUTING - CORE RESULTS")
    print(f"Results generated (UTC): {meta['created_utc']}   |   seed: {meta['seed']}")
    print(f"Embedding model: {meta['embedding_model']}   |   grader: {meta['grader']}")
    print(f"Split sizes - train: {meta['n_train']}, validation: {meta['n_val']}, test: {meta['n_test']}")
    print("Thresholds and the length cutoff were selected on VALIDATION data only; "
          "policy tables below are on the held-out TEST split.")

    show("Dataset composition", pd.read_csv(RESULTS / "dataset_summary.csv")
         .pivot(index="dataset", columns="partition", values="n_questions").reset_index())

    ms = pd.read_csv(RESULTS / "model_summary.csv")
    for scope, title in (("all", "Per-model results, ALL questions"),
                         ("test", "Per-model results, TEST split")):
        s = ms[ms["scope"] == scope]
        show(title, pd.DataFrame({
            "model": s["model"], "params_B": s["params_b"], "provider": s["provider"],
            "n": s["n"], "accuracy_%": s["accuracy"].map(pct),
            "truncated_%": s["truncated_rate"].map(pct),
            "in_tok": s["mean_input_tokens"].round(0), "out_tok": s["mean_output_tokens"].round(0),
            "latency_s": s["mean_latency_s"].round(2),
            "cost_per_q": s["mean_cost_usd"].map(money), "cost_vs_large": s["cost_rel_large"].round(3)}))
    print("\nNotes: costs are ESTIMATES from token counts x per-token price (no real spend on free tiers).")
    print("       hf_local latency is amortised over a GPU batch and is not comparable to API latency.")
    bases = ms.drop_duplicates("model").set_index("model")["price_basis"]
    for n in names:
        if str(bases[n]).startswith("assumed"):
            print(f"       price for {n}: {bases[n]}")

    acc = pd.read_csv(RESULTS / "accuracy_by_group.csv")
    acc = acc[acc["scope"] == "all"].pivot(index="group", columns="model", values="accuracy")
    show("Accuracy (%) by dataset / MATH level, all questions",
         (100 * acc[[n for n in names if n in acc.columns]]).round(1).reset_index())

    pol = pd.read_csv(RESULTS / "policy_comparison_test.csv")
    show("ROUTING POLICIES on the TEST split (95% paired-bootstrap CIs vs always-large)", pd.DataFrame({
        "policy": pol["policy"],
        "param": pol["param"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
        "accuracy_%": pol["accuracy"].map(pct),
        "95%_CI": [("-" if pd.isna(lo) else f"[{100 * lo:.1f}, {100 * hi:.1f}]")
                   for lo, hi in zip(pol.get("acc_ci_low", np.nan), pol.get("acc_ci_high", np.nan))],
        "gap_vs_large_pp": pol["gap_vs_large_pp"].round(1),
        "cost_per_q": pol["mean_cost_usd"].map(money),
        "cost_vs_large": pol["cost_rel_large"].round(3),
        "to_large_%": pol[f"frac_{large}"].map(pct),
        "latency_s": pol["mean_latency_s"].round(2)}))
    print("\nparam: routing threshold tau (learned routers) or length cutoff in characters (heuristic).")
    print("Learned-router costs include the embedding call; Oracle rows use the true answers (upper bound).")

    banner("TARGET CHECK (from the proposal)")
    print(f"Target: accuracy within {meta['target_gap_pp']:.0f} points of always-large AND "
          f"<= {100 * meta['target_cost_fraction']:.0f}% of its estimated cost.")
    for _, r in pol[pol["policy"].str.startswith("Learned router")].iterrows():
        ok_acc = r["gap_vs_large_pp"] >= -meta["target_gap_pp"]
        ok_cost = r["cost_rel_large"] <= meta["target_cost_fraction"]
        print(f"  {r['policy']}: gap {r['gap_vs_large_pp']:+.1f} pp ({'ok' if ok_acc else 'MISSED'}), "
              f"cost {100 * r['cost_rel_large']:.1f}% of large ({'ok' if ok_cost else 'MISSED'})  "
              f"-> {'PASS' if ok_acc and ok_cost else 'FAIL'}")

    q_path = RESULTS / "router_quality.csv"
    if q_path.exists():
        q = pd.read_csv(q_path)
        show("Can difficulty be predicted from the question? AUROC for 'model answers correctly' (TEST)",
             q.rename(columns=lambda c: c.replace("auroc_", "AUROC ")).round(3))
        print("\nAUROC 0.5 = chance. Compare the embedding router to length-only and dataset/level-only features.")

    fa = pd.read_csv(RESULTS / "failure_analysis.csv")
    overall = fa[fa["group_type"] == "overall"].pivot(index="policy", columns="category",
                                                      values="count").fillna(0).astype(int)
    show("Routing outcomes on TEST (counts)", overall.reset_index())
    print("\nsaved_correctly: cheaper model chosen and right | harmful_misroute: cheaper model wrong, large was right")
    print("missed_saving: large chosen but a cheaper model was right | necessary_large: only large was right")
    print("large_model_wrong / both_wrong_no_loss: questions routing cannot fix")
    by_ds = fa[(fa["policy"] == "router_all") & (fa["group_type"].isin(["dataset", "length_quartile"]))
               & fa["category"].isin(["harmful_misroute", "missed_saving"])]
    if len(by_ds):
        show("Where does the all-model router go wrong? (% of group)",
             by_ds.pivot_table(index=["group_type", "group"], columns="category", values="share_of_group",
                               fill_value=0).mul(100).round(1).reset_index())

    ov = RESULTS / "embedding_overhead.csv"
    if ov.exists():
        o = pd.read_csv(ov).iloc[0]
        print(f"\nRouter overhead: {o['embedding_model']} embedding takes "
              f"{o['mean_single_query_latency_ms']:.1f} ms/query on CPU, "
              f"~{o['mean_embed_tokens']:.0f} tokens, ~${o['mean_embed_cost_usd']:.2e}/query (assumed price).")


# -------------------------------------------------------------- verification
def recompute_and_check() -> bool:
    from routing import policies as Pol

    banner("VERIFICATION: recomputing policy metrics from raw per-question predictions")
    meta = json.loads((RESULTS / "router_meta.json").read_text())
    pred = pd.read_csv(RESULTS / "router_predictions.csv")
    names = meta["model_names"]
    data = Pol.EvalData(
        names=names,
        correct=pred[[f"correct_{n}" for n in names]].to_numpy(bool),
        cost=pred[[f"cost_{n}" for n in names]].to_numpy(float),
        latency=pred[[f"latency_{n}" for n in names]].to_numpy(float),
        embed_cost=pred["embed_cost"].to_numpy(float), embed_latency=meta["embed_latency_s"],
        length=pred["length"].to_numpy(float))
    P = pred[[f"p_{n}" for n in names]].to_numpy(float)
    large, small = names.index(meta["fallback"]), names.index(meta["small"])
    order_all = [names.index(n) for n in meta["cascade_order_all"]]
    saved = pd.read_csv(RESULTS / "policy_comparison_test.csv").set_index("policy")

    checks = []
    for k, n in enumerate(names):
        checks.append((f"Always {n}", Pol.evaluate_choice(data, np.full(data.n, k), False)))
    checks.append(("Learned router, 2 models", Pol.evaluate_choice(
        data, Pol.cascade_choice(P, [small, large], meta["tau_2"], large), True)))
    checks.append(("Learned router, all", Pol.evaluate_choice(
        data, Pol.cascade_choice(P, order_all, meta["tau_all"], large), True)))
    checks.append(("Length heuristic", Pol.evaluate_choice(
        data, Pol.length_choice(data.length, meta["length_cutoff_chars"], small, large), False)))
    checks.append(("Oracle, all", Pol.evaluate_choice(data, Pol.oracle_choice(data, order_all, large), False)))

    ok_all = True
    for prefix, m in checks:
        match = [i for i in saved.index if i.startswith(prefix)]
        if not match:
            print(f"  ?  {prefix}: no matching row in policy_comparison_test.csv")
            ok_all = False
            continue
        row = saved.loc[match[0]]
        ok = (abs(row["accuracy"] - m["accuracy"]) < 1e-9
              and abs(row["mean_cost_usd"] - m["mean_cost_usd"]) < 1e-12)
        ok_all &= ok
        print(f"  {'OK ' if ok else 'BAD'} {match[0]:<55} acc {100 * m['accuracy']:.2f}%  "
              f"cost ${m['mean_cost_usd']:.6f}")
    print("\nVERIFIED: recomputed values match the saved tables." if ok_all
          else "\nMISMATCH: saved tables differ from recomputed values.")
    return ok_all


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recompute", action="store_true",
                        help="re-derive policy metrics from router_predictions.csv and compare")
    args = parser.parse_args()

    if (RESULTS / "policy_comparison_test.csv").exists() and (RESULTS / "router_meta.json").exists():
        print_full()
        if args.recompute:
            return 0 if recompute_and_check() else 1
        return 0

    banner("FULL EXPERIMENT RESULTS NOT FOUND")
    print("results/policy_comparison_test.csv is missing. Run the pipeline (see README):\n"
          "  python -m routing.data && python -m routing.collect && python -m routing.labels\n"
          "  python -m routing.embed && python -m routing.train_router\n"
          "Showing the saved midterm pilot results instead.")
    print_pilot()
    return 0


if __name__ == "__main__":
    sys.exit(main())
