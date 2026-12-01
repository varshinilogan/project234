"""Routing policies and their evaluation. numpy only, so results.py can reuse it.

Conventions
-----------
n questions, K models. For each evaluation split we hold
    correct[n, K]  bool    did model k answer question i correctly
    cost[n, K]     float   estimated USD of calling model k on question i
    latency[n, K]  float   seconds of calling model k on question i
A policy is just a `choice[n]` vector of model columns. The router decides
BEFORE any LLM runs, so exactly one LLM call is paid per question; learned
policies additionally pay the (tiny) embedding cost and latency.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EvalData:
    names: list[str]
    correct: np.ndarray
    cost: np.ndarray
    latency: np.ndarray
    embed_cost: np.ndarray      # (n,) per-question embedding cost
    embed_latency: float        # seconds, one embedding call
    length: np.ndarray          # (n,) question length in characters

    @property
    def n(self) -> int:
        return self.correct.shape[0]

    def col(self, name: str) -> int:
        return self.names.index(name)


# ---------------------------------------------------------------- policies
def cascade_choice(P: np.ndarray, order: list[int], tau: float, fallback: int) -> np.ndarray:
    """Cheapest model (in `order`) whose predicted P(correct) >= tau, else `fallback`."""
    choice = np.full(P.shape[0], fallback, dtype=int)
    assigned = np.zeros(P.shape[0], dtype=bool)
    for k in order:
        take = (~assigned) & (P[:, k] >= tau)
        choice[take] = k
        assigned |= take
    return choice


def length_choice(length: np.ndarray, cutoff: float, small: int, large: int) -> np.ndarray:
    """Heuristic baseline: long questions go to the large model."""
    return np.where(length > cutoff, large, small)


def oracle_choice(data: EvalData, order: list[int], fallback: int) -> np.ndarray:
    """Cheapest model that is actually correct (upper bound; uses the answers)."""
    choice = np.full(data.n, fallback, dtype=int)
    assigned = np.zeros(data.n, dtype=bool)
    for k in order:
        take = (~assigned) & data.correct[:, k]
        choice[take] = k
        assigned |= take
    return choice


# -------------------------------------------------------------- evaluation
def evaluate_choice(data: EvalData, choice: np.ndarray, learned: bool) -> dict:
    idx = np.arange(data.n)
    cost = data.cost[idx, choice] + (data.embed_cost if learned else 0.0)
    latency = data.latency[idx, choice] + (data.embed_latency if learned else 0.0)
    out = {
        "accuracy": float(data.correct[idx, choice].mean()),
        "mean_cost_usd": float(cost.mean()),
        "total_cost_usd": float(cost.sum()),
        "mean_latency_s": float(latency.mean()),
    }
    for k, name in enumerate(data.names):
        out[f"frac_{name}"] = float((choice == k).mean())
    return out


def expected_mix_metrics(data: EvalData, fractions: np.ndarray) -> dict:
    """Exact expectation of a policy that ignores the question and sends a
    fixed fraction of traffic to each model (random routing)."""
    acc = data.correct.mean(axis=0)
    cost = data.cost.mean(axis=0)
    lat = data.latency.mean(axis=0)
    out = {
        "accuracy": float(fractions @ acc),
        "mean_cost_usd": float(fractions @ cost),
        "mean_latency_s": float(fractions @ lat),
    }
    out["total_cost_usd"] = out["mean_cost_usd"] * data.n
    for k, name in enumerate(data.names):
        out[f"frac_{name}"] = float(fractions[k])
    return out


def bootstrap_vs_reference(data: EvalData, choice: np.ndarray, ref: int, learned: bool,
                           n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap 95% CIs against always-`ref` on the same questions."""
    rng = np.random.default_rng(seed)
    idx = np.arange(data.n)
    pol_correct = data.correct[idx, choice].astype(float)
    ref_correct = data.correct[:, ref].astype(float)
    pol_cost = data.cost[idx, choice] + (data.embed_cost if learned else 0.0)
    ref_cost = data.cost[:, ref]
    draws = rng.integers(0, data.n, size=(n_boot, data.n))
    acc = pol_correct[draws].mean(axis=1)
    gap = acc - ref_correct[draws].mean(axis=1)
    rel = pol_cost[draws].mean(axis=1) / ref_cost[draws].mean(axis=1)
    lo, hi = 2.5, 97.5
    return {
        "acc_ci_low": float(np.percentile(acc, lo)), "acc_ci_high": float(np.percentile(acc, hi)),
        "gap_pp_ci_low": float(100 * np.percentile(gap, lo)),
        "gap_pp_ci_high": float(100 * np.percentile(gap, hi)),
        "cost_rel_ci_low": float(np.percentile(rel, lo)),
        "cost_rel_ci_high": float(np.percentile(rel, hi)),
    }


def select_threshold(val: EvalData, make_choice, grid, ref: int, gap_pp: float,
                     learned: bool) -> tuple[float, pd.DataFrame]:
    """Pick the policy parameter using VALIDATION data only.

    Rule: among parameters whose validation accuracy is within `gap_pp` points
    of always-`ref`, take the cheapest. If none qualifies, take the most accurate
    (cheapest among ties). Returns (parameter, full sweep table).
    """
    ref_acc = float(val.correct[:, ref].mean())
    rows = []
    for g in grid:
        m = evaluate_choice(val, make_choice(g), learned)
        rows.append({"param": float(g), "accuracy": m["accuracy"],
                     "mean_cost_usd": m["mean_cost_usd"],
                     "frac_large": m[f"frac_{val.names[ref]}"]})
    sweep = pd.DataFrame(rows)
    feasible = sweep[sweep["accuracy"] >= ref_acc - gap_pp / 100.0 - 1e-12]
    if len(feasible):
        best = feasible.sort_values(["mean_cost_usd", "accuracy", "param"],
                                    ascending=[True, False, True]).iloc[0]
    else:
        best = sweep.sort_values(["accuracy", "mean_cost_usd"], ascending=[False, True]).iloc[0]
    return float(best["param"]), sweep


def policy_row(name: str, metrics: dict, ref_metrics: dict, param=np.nan, ci: dict | None = None,
               n: int = 0) -> dict:
    row = {"policy": name, "param": param, "n": n, **metrics}
    row["gap_vs_large_pp"] = 100 * (metrics["accuracy"] - ref_metrics["accuracy"])
    row["cost_rel_large"] = metrics["mean_cost_usd"] / ref_metrics["mean_cost_usd"]
    row.update(ci or {})
    return row
