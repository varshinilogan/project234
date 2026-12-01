"""Train the router, choose thresholds on validation, evaluate ONCE on test.

    python -m routing.train_router

Reads : data/labels.csv, data/embeddings.npy, data/questions.jsonl
Writes: results/*.csv, results/router_meta.json, artifacts/router/{model.safetensors,config.json}

Nothing is tuned on the test partition: the router weights, weight decay,
early-stopping epoch, the routing thresholds and the length-heuristic cutoff
are all selected with train/validation data.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import policies as Pol
from . import router_model
from .inference import save_router

TAU_GRID = np.concatenate([np.linspace(0.0, 0.99, 100), [1.01]])  # 1.01 == always fallback


# ------------------------------------------------------------------ loading
def load_experiment():
    labels = pd.read_csv(C.LABELS_PATH)
    questions = pd.read_json(C.QUESTIONS_PATH, lines=True)
    X_all = np.load(C.EMBEDDINGS_PATH)
    if len(X_all) != len(questions):
        raise SystemExit("embeddings.npy and questions.jsonl are out of sync; re-run routing.embed")
    names = C.MODEL_KEYS

    def wide(col):
        return labels.pivot(index="question_id", columns="model", values=col).reindex(columns=names)

    correct = wide("correct")
    complete = correct.dropna().index
    keep = questions["question_id"].isin(complete).to_numpy()
    dropped = int((~keep).sum())
    if dropped:
        print(f"NOTE: dropping {dropped} questions that lack a response from every model")
    meta = questions[keep].reset_index(drop=True)
    ids = meta["question_id"]
    arrays = {
        "X": X_all[keep],
        "correct": correct.loc[ids].to_numpy().astype(bool),
        "cost": wide("est_cost_usd").loc[ids].to_numpy(dtype=float),
        "latency": wide("latency_seconds").loc[ids].to_numpy(dtype=float),
    }
    meta["length"] = meta["problem"].str.len()

    embed_cost = np.zeros(len(meta))
    embed_latency = 0.0
    if C.EMBEDDING_META_PATH.exists():
        em = pd.read_csv(C.EMBEDDING_META_PATH).set_index("question_id")["embed_tokens"]
        embed_cost = em.loc[ids].to_numpy() * C.EMBEDDING_PRICE_PER_M_TOKENS / 1e6
    overhead = C.RESULTS_DIR / "embedding_overhead.csv"
    if overhead.exists():
        embed_latency = float(pd.read_csv(overhead)["mean_single_query_latency_ms"].iloc[0]) / 1000
    else:
        print("WARNING: results/embedding_overhead.csv missing; router overhead counted as 0")
    return labels, meta, arrays, embed_cost, embed_latency


def make_eval(meta, arrays, embed_cost, embed_latency, mask) -> Pol.EvalData:
    return Pol.EvalData(
        names=list(C.MODEL_KEYS), correct=arrays["correct"][mask], cost=arrays["cost"][mask],
        latency=arrays["latency"][mask], embed_cost=embed_cost[mask],
        embed_latency=embed_latency, length=meta["length"].to_numpy()[mask])


# ---------------------------------------------------------- analysis helpers
def sweep_table(name, data, make_choice, grid, learned, ref):
    rows = []
    for g in grid:
        m = Pol.evaluate_choice(data, make_choice(g), learned)
        rows.append({"policy": name, "param": float(g), "accuracy": m["accuracy"],
                     "mean_cost_usd": m["mean_cost_usd"],
                     "frac_large": m[f"frac_{data.names[ref]}"]})
    return pd.DataFrame(rows)


def categorize(data, choice, large, cheaper):
    idx = np.arange(data.n)
    pol_ok = data.correct[idx, choice]
    large_ok = data.correct[:, large]
    cheaper_ok = data.correct[:, cheaper].any(axis=1) if cheaper else np.zeros(data.n, bool)
    away = choice != large
    cat = np.full(data.n, "", dtype=object)
    cat[away & pol_ok] = "saved_correctly"
    cat[away & ~pol_ok & large_ok] = "harmful_misroute"
    cat[away & ~pol_ok & ~large_ok] = "both_wrong_no_loss"
    cat[~away & large_ok & cheaper_ok] = "missed_saving"
    cat[~away & large_ok & ~cheaper_ok] = "necessary_large"
    cat[~away & ~large_ok] = "large_model_wrong"
    return cat


def failure_table(policy_name, test_meta, cats):
    df = test_meta[["dataset", "subject", "difficulty", "length"]].copy()
    df["category"] = cats
    try:
        df["length_quartile"] = pd.qcut(df["length"], 4, labels=["Q1 short", "Q2", "Q3", "Q4 long"],
                                        duplicates="drop").astype(str)
    except ValueError:
        df["length_quartile"] = "all"
    df["math_level"] = np.where(df["dataset"] == "math", df["difficulty"], "n/a")
    out = []
    for group_type in ("overall", "dataset", "math_level", "subject", "length_quartile"):
        groups = [("all", df)] if group_type == "overall" else list(df.groupby(group_type))
        for label, g in groups:
            if group_type == "math_level" and label == "n/a":
                continue
            counts = g["category"].value_counts()
            for category, count in counts.items():
                out.append({"policy": policy_name, "group_type": group_type, "group": label,
                            "category": category, "count": int(count),
                            "share_of_group": count / len(g), "group_size": len(g)})
    return pd.DataFrame(out)


def _auroc(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        return float("nan")
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


def router_quality_table(meta, arrays, P, masks):
    from sklearn.metrics import roc_auc_score

    tr, te = masks["train"], masks["test"]
    Y, X = arrays["correct"], arrays["X"]
    log_len = np.log1p(meta["length"].to_numpy(dtype=float))[:, None]
    log_len = (log_len - log_len[tr].mean()) / (log_len[tr].std() + 1e-9)
    onehot = pd.get_dummies(meta[["dataset", "subject", "difficulty"]].astype(str)).to_numpy(float)
    feature_sets = {
        "auroc_length_only": log_len,
        "auroc_metadata_only": onehot,
        "auroc_embedding_plus_length": np.hstack([X, log_len]),
    }
    rows = []
    for k, name in enumerate(C.MODEL_KEYS):
        y_tr, y_te = Y[tr, k], Y[te, k]
        row = {"model": name, "n_test": int(te.sum()), "test_accuracy": float(y_te.mean())}
        row["auroc_router"] = (float(roc_auc_score(y_te, P[te, k]))
                               if len(set(y_te)) > 1 else float("nan"))
        for col, feats in feature_sets.items():
            row[col] = _auroc(feats[tr], y_tr, feats[te], y_te)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    labels, meta, arrays, embed_cost, embed_latency = load_experiment()
    names = list(C.MODEL_KEYS)
    K = len(names)
    large, small = names.index(C.LARGE_MODEL), names.index(C.SMALL_MODEL)
    part = meta["partition"].to_numpy()
    masks = {"train": part == C.PARTITIONS[0], "val": part == C.PARTITIONS[1],
             "test": part == C.PARTITIONS[2]}
    for key, m in masks.items():
        if m.sum() == 0:
            raise SystemExit(f"No questions in the {key} partition.")
    X, Y = arrays["X"], arrays["correct"].astype(np.float32)

    # ---- train the router (torch) ------------------------------------------------
    W, b, info = router_model.fit_router(
        X[masks["train"]], Y[masks["train"]], X[masks["val"]], Y[masks["val"]],
        seed=C.SEED, max_epochs=args.max_epochs)
    P = router_model.predict_proba(X, W, b)
    print(f"Router trained: {info}")

    ev = {k: make_eval(meta, arrays, embed_cost, embed_latency, m) for k, m in masks.items()}
    val, test = ev["val"], ev["test"]
    cost_order = [int(k) for k in np.argsort(arrays["cost"][masks["train"]].mean(axis=0))]
    order2 = [small, large]

    # ---- select every free parameter on VALIDATION ----------------------------------
    gap = C.TARGET_ACCURACY_GAP_PP
    tau5, sweep5_val = Pol.select_threshold(
        val, lambda t: Pol.cascade_choice(P[masks["val"]], cost_order, t, large),
        TAU_GRID, large, gap, learned=True)
    tau2, sweep2_val = Pol.select_threshold(
        val, lambda t: Pol.cascade_choice(P[masks["val"]], order2, t, large),
        TAU_GRID, large, gap, learned=True)
    train_len = meta["length"].to_numpy()[masks["train"]]
    cutoffs = np.unique(np.concatenate([[-1.0], np.percentile(train_len, np.arange(0, 101, 2)),
                                        [np.inf]]))
    cutoff, sweep_len_val = Pol.select_threshold(
        val, lambda c: Pol.length_choice(val.length, c, small, large),
        cutoffs, large, gap, learned=False)

    # ---- evaluate on TEST (read-only from here on) ------------------------------------
    Pt = P[masks["test"]]
    ref = Pol.evaluate_choice(test, np.full(test.n, large), learned=False)
    rows = []

    def add(name, choice=None, learned=False, param=np.nan, expected=None):
        if expected is not None:
            metrics, ci = expected, {}
        else:
            metrics = Pol.evaluate_choice(test, choice, learned)
            ci = Pol.bootstrap_vs_reference(test, choice, large, learned, seed=C.SEED)
        rows.append(Pol.policy_row(name, metrics, ref, param, ci, test.n))

    for k, name in enumerate(names):
        add(f"Always {name}", np.full(test.n, k))
    half = np.zeros(K); half[small] = half[large] = 0.5
    add(f"Random 50/50 {names[small]} / {names[large]}", expected=Pol.expected_mix_metrics(test, half))
    add(f"Random uniform over all {K} models",
        expected=Pol.expected_mix_metrics(test, np.full(K, 1.0 / K)))
    add(f"Length heuristic ({names[small]} / {names[large]})",
        Pol.length_choice(test.length, cutoff, small, large), False, cutoff)

    choice2 = Pol.cascade_choice(Pt, order2, tau2, large)
    choice5 = Pol.cascade_choice(Pt, cost_order, tau5, large)
    add(f"Learned router, 2 models ({names[small]} / {names[large]})", choice2, True, tau2)
    add(f"Learned router, all {K} models", choice5, True, tau5)
    for label, ch in ((f"2 models", choice2), (f"all {K} models", choice5)):
        mix = np.bincount(ch, minlength=K) / test.n
        add(f"Random, same model mix as router ({label})", expected=Pol.expected_mix_metrics(test, mix))
    add(f"Oracle, 2 models", Pol.oracle_choice(test, order2, large))
    add(f"Oracle, all {K} models", Pol.oracle_choice(test, cost_order, large))
    policy_df = pd.DataFrame(rows)

    # ---- write outputs -----------------------------------------------------------------
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = C.RESULTS_DIR
    meta.groupby(["dataset", "partition"]).size().rename("n_questions").reset_index() \
        .to_csv(out / "dataset_summary.csv", index=False)

    lab = labels[labels["question_id"].isin(meta["question_id"])].copy()
    lab["is_test"] = lab["partition"] == C.PARTITIONS[2]
    summaries = []
    for scope, frame in (("all", lab), ("test", lab[lab["is_test"]])):
        g = frame.groupby("model")
        s = pd.DataFrame({
            "n": g.size(), "accuracy": g["correct"].mean(),
            "truncated_rate": g["finish_reason"].apply(lambda x: (x == "length").mean()),
            "mean_input_tokens": g["input_tokens"].mean(), "mean_output_tokens": g["output_tokens"].mean(),
            "mean_latency_s": g["latency_seconds"].mean(), "mean_cost_usd": g["est_cost_usd"].mean(),
            "total_cost_usd": g["est_cost_usd"].sum()}).reindex(names)
        s["cost_rel_large"] = s["mean_cost_usd"] / s.loc[C.LARGE_MODEL, "mean_cost_usd"]
        s.insert(0, "scope", scope)
        s["params_b"] = [C.MODELS[n].params_b for n in s.index]
        s["provider"] = [C.MODELS[n].provider for n in s.index]
        s["price_in_per_m"] = [C.MODELS[n].price_in for n in s.index]
        s["price_out_per_m"] = [C.MODELS[n].price_out for n in s.index]
        s["price_basis"] = [C.MODELS[n].price_basis for n in s.index]
        s["latency_kind"] = [lab.loc[lab["model"] == n, "latency_kind"].iloc[0] for n in s.index]
        summaries.append(s.reset_index(names="model"))
    pd.concat(summaries).to_csv(out / "model_summary.csv", index=False)

    acc_rows = []
    for scope, frame in (("all", lab), ("test", lab[lab["is_test"]])):
        for dataset, g in frame.groupby("dataset"):
            for model, gm in g.groupby("model"):
                acc_rows.append({"scope": scope, "group": dataset, "model": model,
                                 "n": len(gm), "accuracy": gm["correct"].mean()})
        for level, g in frame[frame["dataset"] == "math"].groupby("difficulty"):
            for model, gm in g.groupby("model"):
                acc_rows.append({"scope": scope, "group": f"math {level}", "model": model,
                                 "n": len(gm), "accuracy": gm["correct"].mean()})
    pd.DataFrame(acc_rows).to_csv(out / "accuracy_by_group.csv", index=False)

    policy_df.to_csv(out / "policy_comparison_test.csv", index=False)

    sweeps = [sweep5_val.assign(policy="router_all", split="validation"),
              sweep2_val.assign(policy="router_2", split="validation"),
              sweep_len_val.assign(policy="length_heuristic", split="validation"),
              sweep_table("router_all", test, lambda t: Pol.cascade_choice(Pt, cost_order, t, large),
                          TAU_GRID, True, large).assign(split="test")]
    pd.concat(sweeps).to_csv(out / "threshold_sweeps.csv", index=False)

    cheaper = cost_order[:cost_order.index(large)]
    test_meta = meta[masks["test"]].reset_index(drop=True)
    fails = pd.concat([
        failure_table("router_all", test_meta, categorize(test, choice5, large, cheaper)),
        failure_table("router_2", test_meta, categorize(test, choice2, large, [small]))])
    fails.to_csv(out / "failure_analysis.csv", index=False)

    if not args.skip_ablation:
        router_quality_table(meta, arrays, P, masks).to_csv(out / "router_quality.csv", index=False)

    pred = test_meta[["question_id", "dataset", "subject", "difficulty", "length"]].copy()
    pred["embed_cost"] = embed_cost[masks["test"]]
    for k, n in enumerate(names):
        pred[f"p_{n}"] = Pt[:, k]
        pred[f"correct_{n}"] = test.correct[:, k]
        pred[f"cost_{n}"] = test.cost[:, k]
        pred[f"latency_{n}"] = test.latency[:, k]
    pred["choice_router_all"] = [names[i] for i in choice5]
    pred["choice_router_2"] = [names[i] for i in choice2]
    pred.to_csv(out / "router_predictions.csv", index=False)

    grader_file = C.DATA_DIR / "grader_version.txt"
    router_meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": C.SEED,
        "model_names": names, "fallback": C.LARGE_MODEL, "small": C.SMALL_MODEL,
        "cascade_order_all": [names[i] for i in cost_order],
        "tau_all": tau5, "tau_2": tau2, "length_cutoff_chars": float(cutoff),
        "embed_latency_s": embed_latency, "embedding_model": C.EMBEDDING_MODEL,
        "target_gap_pp": gap, "target_cost_fraction": C.TARGET_COST_FRACTION,
        "n_train": int(masks["train"].sum()), "n_val": int(masks["val"].sum()),
        "n_test": int(masks["test"].sum()), "training": info,
        "grader": grader_file.read_text().strip() if grader_file.exists() else "unknown",
    }
    (out / "router_meta.json").write_text(json.dumps(router_meta, indent=2, default=str))

    mean_cost = {n: float(arrays["cost"][masks["train"], k].mean()) for k, n in enumerate(names)}
    save_router(C.ARTIFACT_DIR, W, b, {
        "model_names": names, "embedding_model": C.EMBEDDING_MODEL, "input_dim": int(X.shape[1]),
        "threshold": tau5, "threshold_two_model": tau2, "fallback": C.LARGE_MODEL,
        "cascade_order": [names[i] for i in cost_order], "mean_cost_usd": mean_cost,
        "training": info, "trained_utc": router_meta["created_utc"]})
    print(f"Saved results to {out} and router weights to {C.ARTIFACT_DIR}")
    print(policy_df[["policy", "accuracy", "mean_cost_usd", "cost_rel_large"]].to_string(index=False))


if __name__ == "__main__":
    main()
