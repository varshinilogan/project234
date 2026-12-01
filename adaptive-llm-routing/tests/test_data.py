import numpy as np
import pandas as pd

from routing import config as C
from routing.data import assign_partitions, format_mcq_prompt, stratified_sample


def frame():
    rows = []
    for ds, n in (("math", 100), ("mmlu_pro", 100)):
        for i in range(n):
            rows.append({"question_id": f"{ds}{i}", "dataset": ds, "subject": f"s{i % 7}"})
    return pd.DataFrame(rows)


def test_stratified_sample_is_balanced_and_seeded():
    df = frame()
    a = stratified_sample(df[df.dataset == "math"], "subject", 70, seed=1)
    assert len(a) == 70 and a["subject"].value_counts().nunique() == 1  # 10 per subject
    b = stratified_sample(df[df.dataset == "math"], "subject", 70, seed=1)
    assert a["question_id"].tolist() == b["question_id"].tolist()


def test_partitions_are_disjoint_and_60_20_20_per_dataset():
    df = frame()
    df["partition"] = assign_partitions(df, seed=5)
    counts = df.groupby(["dataset", "partition"]).size().unstack()
    assert counts[C.PARTITIONS[0]].tolist() == [60, 60]
    assert counts[C.PARTITIONS[1]].tolist() == [20, 20]
    assert counts[C.PARTITIONS[2]].tolist() == [20, 20]
    assert df["question_id"].is_unique and df["partition"].notna().all()


def test_mcq_prompt_skips_padding_options():
    prompt = format_mcq_prompt("Which?", ["a", "b", "N/A", "N/A"])
    assert "A. a" in prompt and "B. b" in prompt and "C." not in prompt
