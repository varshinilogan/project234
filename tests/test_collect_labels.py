"""Collection is resumable and labelling works end to end, using fake providers."""
import pandas as pd

from routing import collect, labels
from routing import config as C
from routing.providers import GenResult, Provider, RateLimited


class FakeProvider(Provider):
    def __init__(self, batch=False, fail_first=False):
        self.supports_batch, self.batch_size, self.calls = batch, 2, 0
        self.fail_first = fail_first

    def _answer(self, messages):
        self.calls += 1
        user = messages[-1]["content"]
        text = "Answer: B" if "options" in user else r"The result is \boxed{4}"
        return GenResult(text, "stop", 10, 20, 0.5, returned_model="fake")

    def generate(self, spec, messages, max_tokens, temperature):
        if self.fail_first:
            self.fail_first = False
            raise RateLimited(retry_after=0)
        return self._answer(messages)

    def generate_batch(self, spec, batch_messages, max_tokens, temperature):
        return [self._answer(m) for m in batch_messages]


def questions():
    return pd.DataFrame([
        {"question_id": "m1", "partition": "router_train", "dataset": "math", "subject": "algebra",
         "difficulty": "Level 4", "problem": "2+2", "prompt": "2+2", "gold": r"\boxed{4}"},
        {"question_id": "q1", "partition": "router_test", "dataset": "mmlu_pro", "subject": "law",
         "difficulty": "", "problem": "stem", "prompt": "stem\n\nA. x\nB. y options", "gold": "B"},
        {"question_id": "m2", "partition": "router_validation", "dataset": "math", "subject": "geometry",
         "difficulty": "Level 5", "problem": "3+3", "prompt": "3+3", "gold": r"\boxed{6}"}])


def run(monkeypatch, tmp_path, provider, key):
    monkeypatch.setattr(collect, "get_provider", lambda name: provider)
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    collect.collect_model(C.MODELS[key], questions(), tmp_path, limit=None, dry_run=False)


def test_resume_skips_cached_and_survives_rate_limit(monkeypatch, tmp_path):
    p = FakeProvider(fail_first=True)
    run(monkeypatch, tmp_path, p, "gpt-oss-20b")
    assert p.calls == 3 and len(list(tmp_path.glob("*.json"))) == 3
    again = FakeProvider()
    run(monkeypatch, tmp_path, again, "gpt-oss-20b")
    assert again.calls == 0  # nothing re-requested


def test_batched_provider_and_changed_prompt_busts_cache(monkeypatch, tmp_path):
    p = FakeProvider(batch=True)
    run(monkeypatch, tmp_path, p, "smollm2-360m")
    assert p.calls == 3
    q = questions().iloc[0]
    spec = C.MODELS["smollm2-360m"]
    changed = dict(q); changed["prompt"] = "different prompt"
    assert collect.cache_path(tmp_path, "m1", spec.key, collect.build_request(spec, q)) != \
           collect.cache_path(tmp_path, "m1", spec.key, collect.build_request(spec, changed))


def test_labels_grade_and_cost(monkeypatch, tmp_path):
    for key in C.MODEL_KEYS:
        run(monkeypatch, tmp_path, FakeProvider(), key)
    df, missing = labels.build_labels(questions(), tmp_path)
    assert not missing and len(df) == 3 * len(C.MODEL_KEYS)
    by_id = df[df["model"] == "gpt-oss-20b"].set_index("question_id")
    assert by_id.loc["m1", "correct"] and not by_id.loc["m2", "correct"] and by_id.loc["q1", "correct"]
    spec = C.MODELS["gpt-oss-120b"]
    row = df[(df["model"] == "gpt-oss-120b") & (df["question_id"] == "m1")].iloc[0]
    assert abs(row["est_cost_usd"] - spec.cost(10, 20)) < 1e-15


def test_first_restricts_every_model_to_same_questions(monkeypatch, tmp_path):
    p = FakeProvider()
    monkeypatch.setattr(collect, "get_provider", lambda name: p)
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    collect.collect_model(C.MODELS["gpt-oss-20b"], questions(), tmp_path, None, False, first=2)
    assert p.calls == 2 and {f.name.split("_gpt")[0] for f in tmp_path.glob("*.json")} == {"m1", "q1"}
