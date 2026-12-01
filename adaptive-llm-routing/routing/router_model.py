"""The learned router: one logistic head per model on a frozen question embedding.

    p_k(x) = sigmoid(w_k . x + b_k)        trained with binary cross-entropy + Adam

Only the (K x 384) weight matrix and K biases are learned. The embedding model
and every LLM stay frozen. PyTorch is used for training only; the function
returns plain numpy arrays so inference needs no torch (see inference.py).
"""
from __future__ import annotations

import copy

import numpy as np

from . import config as C


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def predict_proba(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return sigmoid(X @ W.T + b)


def fit_router(X_train, Y_train, X_val, Y_val, seed: int = C.SEED,
               weight_decays=(0.0, 1e-4, 1e-3, 1e-2), lr: float = 1e-2,
               max_epochs: int = 300, patience: int = 25, batch_size: int = 64):
    """Train with BCE + Adam; pick weight decay and stopping epoch on validation loss.

    X_*: (n, d) float embeddings.  Y_*: (n, K) 0/1 correctness labels.
    Returns (W[K, d], b[K], info dict).
    """
    import torch
    from torch import nn

    Xt = torch.tensor(X_train, dtype=torch.float32)
    Yt = torch.tensor(Y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    Yv = torch.tensor(Y_val, dtype=torch.float32)
    d, K = Xt.shape[1], Yt.shape[1]
    loss_fn = nn.BCEWithLogitsLoss()  # mean over all n*K entries = the loss in the report

    best = None
    for wd in weight_decays:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        model = nn.Linear(d, K)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        run_best = {"val_loss": float("inf"), "epoch": 0, "state": None}
        stale = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            for batch in torch.randperm(len(Xt), generator=gen).split(batch_size):
                optimizer.zero_grad()
                loss_fn(model(Xt[batch]), Yt[batch]).backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(Xv), Yv).item()
            if val_loss < run_best["val_loss"] - 1e-6:
                run_best = {"val_loss": val_loss, "epoch": epoch,
                            "state": copy.deepcopy(model.state_dict())}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        run_best["weight_decay"] = wd
        if best is None or run_best["val_loss"] < best["val_loss"]:
            best = run_best

    W = best["state"]["weight"].numpy().astype(np.float32)
    b = best["state"]["bias"].numpy().astype(np.float32)
    info = {"weight_decay": best["weight_decay"], "best_epoch": best["epoch"],
            "val_bce": best["val_loss"], "lr": lr, "batch_size": batch_size,
            "optimizer": "Adam", "loss": "BCEWithLogits (mean over questions x models)"}
    return W, b, info
