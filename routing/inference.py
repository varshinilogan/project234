"""Load a trained router and route a single question. No torch required.

    bundle = load_router("artifacts/router")            # or a Hugging Face repo id
    decision = bundle.route("What is the sum of the first 20 odd numbers?")
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as C
from .router_model import predict_proba

_EMBEDDER = {}


def embed_query(text: str, model_name: str = C.EMBEDDING_MODEL) -> np.ndarray:
    if model_name not in _EMBEDDER:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER[model_name] = SentenceTransformer(model_name, device="cpu")
    return _EMBEDDER[model_name].encode([text], normalize_embeddings=True)[0].astype(np.float32)


@dataclass
class RouterBundle:
    names: list[str]
    W: np.ndarray
    b: np.ndarray
    config: dict

    @property
    def threshold(self) -> float:
        return float(self.config["threshold"])

    def probabilities(self, embedding: np.ndarray) -> dict[str, float]:
        p = predict_proba(embedding[None, :], self.W, self.b)[0]
        return {name: float(v) for name, v in zip(self.names, p)}

    def choose(self, probs: dict[str, float], tau: float | None = None) -> str:
        tau = self.threshold if tau is None else tau
        for name in self.config["cascade_order"]:
            if probs[name] >= tau:
                return name
        return self.config["fallback"]

    def route(self, question: str, tau: float | None = None) -> dict:
        probs = self.probabilities(embed_query(question, self.config["embedding_model"]))
        chosen = self.choose(probs, tau)
        costs = self.config["mean_cost_usd"]
        fallback = self.config["fallback"]
        return {
            "question": question, "chosen_model": chosen, "p_correct": probs,
            "threshold": self.threshold if tau is None else tau,
            "est_cost_usd": costs[chosen], "est_cost_if_always_large_usd": costs[fallback],
            "est_saving_vs_large": 1 - costs[chosen] / costs[fallback],
        }


def load_router(location: str | Path = C.ARTIFACT_DIR) -> RouterBundle:
    """`location` is a local folder, or a Hugging Face repo id such as 'user/name'."""
    folder = Path(location)
    if not folder.exists():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(str(location)))
    config = json.loads((folder / "config.json").read_text())
    if (folder / "model.safetensors").exists():
        from safetensors.numpy import load_file

        tensors = load_file(str(folder / "model.safetensors"))
    else:
        tensors = dict(np.load(folder / "model.npz"))
    return RouterBundle(config["model_names"], tensors["weight"], tensors["bias"], config)


def save_router(folder: Path, W: np.ndarray, b: np.ndarray, config: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.numpy import save_file

        save_file({"weight": W.astype(np.float32), "bias": b.astype(np.float32)},
                  str(folder / "model.safetensors"))
    except ImportError:  # still loadable by load_router
        np.savez(folder / "model.npz", weight=W.astype(np.float32), bias=b.astype(np.float32))
    (folder / "config.json").write_text(json.dumps(config, indent=2))
