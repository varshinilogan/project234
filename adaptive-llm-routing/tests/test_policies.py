import numpy as np

from routing import config as C
from routing import policies as Pol


def toy():
    # 4 questions, models ordered cheap -> large: [tiny, small, large]
    correct = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=bool)
    cost = np.tile(np.array([1.0, 2.0, 4.0]), (4, 1))
    latency = np.tile(np.array([0.1, 0.2, 0.4]), (4, 1))
    return Pol.EvalData(["tiny", "small", "large"], correct, cost, latency,
                        embed_cost=np.full(4, 0.01), embed_latency=0.05,
                        length=np.array([10, 20, 30, 40.0]))


def test_cascade_picks_cheapest_passing_model():
    P = np.array([[.9, .9, .9], [.2, .8, .9], [.1, .3, .9], [.1, .1, .2]])
    choice = Pol.cascade_choice(P, [0, 1, 2], tau=0.7, fallback=2)
    assert choice.tolist() == [0, 1, 2, 2]  # nobody passes on q4 -> fallback


def test_oracle_and_metrics():
    d = toy()
    choice = Pol.oracle_choice(d, [0, 1, 2], fallback=2)
    assert choice.tolist() == [0, 1, 2, 2]
    m = Pol.evaluate_choice(d, choice, learned=False)
    assert m["accuracy"] == 0.75
    assert np.isclose(m["mean_cost_usd"], (1 + 2 + 4 + 4) / 4)
    learned = Pol.evaluate_choice(d, choice, learned=True)
    assert np.isclose(learned["mean_cost_usd"], m["mean_cost_usd"] + 0.01)
    assert np.isclose(learned["mean_latency_s"], m["mean_latency_s"] + 0.05)


def test_random_mix_is_exact_expectation():
    d = toy()
    m = Pol.expected_mix_metrics(d, np.array([0.0, 0.5, 0.5]))
    assert np.isclose(m["accuracy"], 0.5 * 0.5 + 0.5 * 0.75)
    assert np.isclose(m["mean_cost_usd"], 0.5 * 2 + 0.5 * 4)


def test_select_threshold_uses_cheapest_feasible_else_most_accurate():
    d = toy()
    P = np.array([[.9, .9, .9], [.2, .8, .9], [.1, .3, .9], [.1, .1, .2]])
    make = lambda t: Pol.cascade_choice(P, [0, 1, 2], t, 2)
    tau, sweep = Pol.select_threshold(d, make, np.linspace(0, 1, 11), ref=2, gap_pp=0.0, learned=False)
    best = Pol.evaluate_choice(d, make(tau), False)
    assert best["accuracy"] >= d.correct[:, 2].mean() - 1e-12
    # no cheaper feasible alternative exists in the sweep
    feasible = sweep[sweep["accuracy"] >= d.correct[:, 2].mean() - 1e-12]
    assert best["mean_cost_usd"] <= feasible["mean_cost_usd"].min() + 1e-12


def test_bootstrap_is_deterministic_and_zero_for_reference():
    d = toy()
    ci = Pol.bootstrap_vs_reference(d, np.full(4, 2), ref=2, learned=False, seed=1)
    assert ci["gap_pp_ci_low"] == 0 and ci["gap_pp_ci_high"] == 0
    assert ci == Pol.bootstrap_vs_reference(d, np.full(4, 2), ref=2, learned=False, seed=1)


def test_price_assumptions_are_ordered_by_size():
    tiny, qwen, llama = (C.MODELS[k] for k in ("smollm2-360m", "qwen2.5-0.5b", "llama-3.2-1b"))
    assert tiny.price_out < qwen.price_out < llama.price_out
    assert tiny.params_b < 0.5 and 0.45 <= qwen.params_b <= 0.55 and 1.0 <= llama.params_b <= 1.3
