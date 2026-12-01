"""Embed every question with a frozen sentence-transformer (CPU is fine).

    python -m routing.embed

Writes data/embeddings.npy, data/embedding_meta.csv (token counts) and
results/embedding_overhead.csv (measured router latency and estimated cost).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config as C


def main() -> None:
    from sentence_transformers import SentenceTransformer

    questions = pd.read_json(C.QUESTIONS_PATH, lines=True)
    texts = questions["problem"].tolist()
    model = SentenceTransformer(C.EMBEDDING_MODEL, device="cpu")

    X = model.encode(texts, batch_size=64, normalize_embeddings=True,
                     show_progress_bar=True).astype(np.float32)
    np.save(C.EMBEDDINGS_PATH, X)

    tokens = [len(model.tokenizer(t, truncation=True, max_length=model.max_seq_length)["input_ids"])
              for t in texts]
    meta = pd.DataFrame({"question_id": questions["question_id"], "embed_tokens": tokens})
    meta.to_csv(C.EMBEDDING_META_PATH, index=False)

    # Router overhead at inference time = embedding ONE query, so time single calls.
    sample = [texts[i] for i in np.random.default_rng(C.SEED).choice(len(texts), 50, replace=False)]
    model.encode(sample[0])  # warm-up
    start = time.perf_counter()
    for text in sample:
        model.encode(text, normalize_embeddings=True)
    single_ms = 1000 * (time.perf_counter() - start) / len(sample)

    C.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame([{
        "embedding_model": C.EMBEDDING_MODEL,
        "embedding_dim": X.shape[1],
        "mean_single_query_latency_ms": single_ms,
        "mean_embed_tokens": float(np.mean(tokens)),
        "assumed_price_per_m_tokens_usd": C.EMBEDDING_PRICE_PER_M_TOKENS,
        "mean_embed_cost_usd": float(np.mean(tokens)) * C.EMBEDDING_PRICE_PER_M_TOKENS / 1e6,
    }]).to_csv(C.RESULTS_DIR / "embedding_overhead.csv", index=False)
    print(f"Embedded {len(texts)} questions -> {X.shape}; single-query latency {single_ms:.1f} ms")


if __name__ == "__main__":
    main()
