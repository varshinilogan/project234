"""End-to-end check of train_router -> results.py -> inference on synthetic data.

Only the PyTorch fit is replaced (by an sklearn logistic regression with the
same interface); everything else is the real code path.
"""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest

from routing import config as C
from routing import inference, router_model, train_router

ROOT = C.ROOT


def make_experiment(tmp_path, n=900, d=384, seed=0):
    rng = np.random.default_rng(seed)
    names = C.MODEL_KEYS
    ability = np.array([-2.5, -1.5, -0.5, 1.0, 2.5])
    difficulty = rng.normal(size=n)
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    X = rng.normal(size=(n, d)) * 0.1 + difficulty[:, None] * direction * 0.5
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    X = X.astype(np.float32)

    dataset = np.where(np.arange(n) < n // 2, "math", "mmlu_pro")
    part = np.empty(n, dtype=object)
    for ds in ("math", "mmlu_pro"):
        idx = np.where(dataset == ds)[0]
        cut1, cut2 = int(.6 * len(idx)), int(.8 * len(idx))
        part[idx[:cut1]], part[idx[cut1:cut2]], part[idx[cut2:]] = C.PARTITIONS
    qid = [f"q{i}" for i in range(n)]
    questions = pd.DataFrame({
        "question_id": qid, "partition": part, "dataset": dataset,
        "subject": rng.choice(["a", "b", "c"], n),
        "difficulty": np.where(dataset == "math", rng.choice(["Level 3", "Level 4", "Level 5"], n), ""),
        "problem": ["x" * int(40 + 30 * (d_ + 3)) for d_ in difficulty],
        "prompt": "p", "gold": "g", "source": "synthetic"})
    tmp_data = tmp_path / "data"
    tmp_data.mkdir()
    questions.to_json(tmp_data / "questions.jsonl", orient="records", lines=True)
    np.save(tmp_data / "embeddings.npy", X)
    pd.DataFrame({"question_id": qid, "embed_tokens": 30}).to_csv(tmp_data / "embedding_meta.csv", index=False)

    rows = []
    for k, name in enumerate(names):
        p = 1 / (1 + np.exp(-(ability[k] - 1.5 * difficulty)))
        ok = rng.random(n) < p
        for i in range(n):
            rows.append({
                "question_id": qid[i], "dataset": dataset[i], "partition": part[i],
                "subject": questions.subject[i], "difficulty": questions.difficulty[i],
                "model": name, "correct": bool(ok[i]),
                "finish_reason": "length" if rng.random() < 0.03 else "stop",
                "input_tokens": 150, "output_tokens": int(300 + 100 * k * rng.random()),
                "latency_seconds": 0.3 + 0.3 * k, "latency_kind": "per_request",
                "est_cost_usd": C.MODELS[name].cost(150, 300 + 100 * k)})
    pd.DataFrame(rows).to_csv(tmp_data / "labels.csv", index=False)
    return tmp_data


def sklearn_fit_router(X_tr, Y_tr, X_va, Y_va, **kwargs):
    from sklearn.linear_model import LogisticRegression

    W, b = [], []
    for k in range(Y_tr.shape[1]):
        clf = LogisticRegression(C=10.0, max_iter=2000).fit(X_tr, Y_tr[:, k])
        W.append(clf.coef_[0]); b.append(clf.intercept_[0])
    return np.array(W, np.float32), np.array(b, np.float32), {"weight_decay": "stub", "best_epoch": 0,
                                                           "val_bce": float("nan")}


@pytest.fixture()
def experiment(tmp_path, monkeypatch):
    data = make_experiment(tmp_path)
    results, artifacts = tmp_path / "results", tmp_path / "artifacts"
    results.mkdir()
    for attr, value in {
        "DATA_DIR": data, "QUESTIONS_PATH": data / "questions.jsonl", "LABELS_PATH": data / "labels.csv",
        "EMBEDDINGS_PATH": data / "embeddings.npy", "EMBEDDING_META_PATH": data / "embedding_meta.csv",
        "RESULTS_DIR": results, "ARTIFACT_DIR": artifacts,
    }.items():
        monkeypatch.setattr(C, attr, value)
    pd.DataFrame([{  # same schema as routing/embed.py writes
        "embedding_model": C.EMBEDDING_MODEL, "embedding_dim": 384,
        "mean_single_query_latency_ms": 12.0, "mean_embed_tokens": 30.0,
        "assumed_price_per_m_tokens_usd": C.EMBEDDING_PRICE_PER_M_TOKENS,
        "mean_embed_cost_usd": 30 * C.EMBEDDING_PRICE_PER_M_TOKENS / 1e6,
    }]).to_csv(results / "embedding_overhead.csv", index=False)
    monkeypatch.setattr(router_model, "fit_router", sklearn_fit_router)
    monkeypatch.setattr(sys, "argv", ["train_router"])
    train_router.main()
    return results, artifacts


def load_results_script(results_dir):
    spec = importlib.util.spec_from_file_location("results_script", ROOT / "results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RESULTS = results_dir
    return module


def test_outputs_exist_and_test_split_is_clean(experiment):
    results, _ = experiment
    for name in ("policy_comparison_test.csv", "model_summary.csv", "failure_analysis.csv",
                 "router_quality.csv", "threshold_sweeps.csv", "router_predictions.csv",
                 "router_meta.json", "dataset_summary.csv", "accuracy_by_group.csv"):
        assert (results / name).exists(), name
    meta = json.loads((results / "router_meta.json").read_text())
    pred = pd.read_csv(results / "router_predictions.csv")
    assert len(pred) == meta["n_test"] == 180
    pol = pd.read_csv(results / "policy_comparison_test.csv").set_index("policy")
    # sanity relations that must hold for any data
    assert pol.loc["Oracle, all 5 models", "accuracy"] >= pol.loc["Always gpt-oss-120b", "accuracy"]
    assert pol.loc["Oracle, all 5 models", "mean_cost_usd"] <= pol.loc["Always gpt-oss-120b", "mean_cost_usd"]
    assert np.isclose(pol.loc["Always gpt-oss-120b", "cost_rel_large"], 1.0)


def test_router_beats_matched_random_on_synthetic_signal(experiment):
    results, _ = experiment
    pol = pd.read_csv(results / "policy_comparison_test.csv").set_index("policy")
    router = pol.loc["Learned router, all 5 models"]
    random = pol.loc["Random, same model mix as router (all 5 models)"]
    assert router["accuracy"] > random["accuracy"]
    assert router["cost_rel_large"] < 1.0


def test_results_script_prints_and_verifies(experiment, capsys):
    results, _ = experiment
    script = load_results_script(results)
    assert script.main.__call__ is not None
    sys.argv = ["results.py", "--recompute"]
    assert script.main() == 0
    out = capsys.readouterr().out
    assert "ROUTING POLICIES" in out and "TARGET CHECK" in out
    assert "VERIFIED: recomputed values match" in out


def test_saved_router_roundtrip_and_choice(experiment):
    _, artifacts = experiment
    bundle = inference.load_router(artifacts)
    X = np.load(C.EMBEDDINGS_PATH)
    probs = bundle.probabilities(X[0])
    assert set(probs) == set(C.MODEL_KEYS) and all(0 <= v <= 1 for v in probs.values())
    assert bundle.choose(probs, tau=1.01) == C.LARGE_MODEL      # nobody passes -> fallback
    assert bundle.choose(probs, tau=0.0) == bundle.config["cascade_order"][0]


def load_publish_script():
    spec = importlib.util.spec_from_file_location("hf_publish", ROOT / "scripts" / "hf_publish.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_card_filled_from_results(experiment):
    results, artifacts = experiment
    card = load_publish_script().render_model_card("user/router", "https://gh/x", "https://hf/s",
                                                   results, artifacts)
    assert "{{" not in card and card.startswith("---")
    assert "Learned router, all 5 models" in card and "user/router" in card
    pol = pd.read_csv(results / "policy_comparison_test.csv").set_index("policy")
    acc = 100 * pol.loc["Always gpt-oss-120b", "accuracy"]
    assert f"{acc:.1f}" in card  # number in the card == number in the results CSV


def test_model_card_refuses_without_results(tmp_path):
    with pytest.raises(SystemExit):
        load_publish_script().render_model_card("u/r", "g", "s", tmp_path, tmp_path)


def test_route_one_question_with_stub_embedder(experiment, monkeypatch):
    _, artifacts = experiment
    X = np.load(C.EMBEDDINGS_PATH)
    monkeypatch.setattr(inference, "embed_query", lambda text, model_name=None: X[3])
    decision = inference.load_router(artifacts).route("anything")
    assert decision["chosen_model"] in C.MODEL_KEYS
    assert set(decision["p_correct"]) == set(C.MODEL_KEYS)
    assert decision["est_cost_if_always_large_usd"] > 0
