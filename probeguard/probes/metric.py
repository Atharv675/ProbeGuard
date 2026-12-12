"""Metric-learning (distance) probe, TaskTracker-inspired (Phase 3, T4).

TaskTracker's second probe family embeds the hidden state BEFORE the document (task only) and
AFTER it, and calls a large embedding distance "task drift". Ours:

    f(h) = W2 . GELU(W1 . standardise(h))               (shared for before and after)
    score = || f(after) - f(before) ||_2                 (high = drift = injection)

trained with a margin ranking (triplet-style) loss over pairs of training rows:

    loss = mean( relu( d(clean row) - d(attack row) + margin ) )

The anchor of each distance is the row's OWN task state, so clean and attack rows need not share
a task. The ``standard`` and ``matched`` kinds use exactly the same rows as the linear probes
(``linear.training_rows``); clean rows are drawn uniformly from the kind's clean pool, so, as for
the linear probes, a difference comes from WHICH negatives are seen. Every hyperparameter is
fixed in advance (``MetricConfig``); dev is saturated, so nothing is tuned (DECISIONS 2026-12-11).
This is an adaptation, not a reproduction of TaskTracker's exact triplet network.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

F32 = npt.NDArray[np.float32]


@dataclass(frozen=True)
class MetricConfig:
    hidden: int = 1024
    embed: int = 256
    margin: float = 1.0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.1
    batch: int = 256
    epochs: int = 5  # passes over the attack rows
    score_chunk: int = 8192


class Embedder(nn.Module):
    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, dim: int, cfg: MetricConfig) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.net = nn.Sequential(
            nn.Linear(dim, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.embed),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net((h - self.mean) / self.scale)
        return out


def _stats(*arrays: F32, chunk: int = 8192) -> tuple[F32, F32]:
    """Per-feature mean and std over the rows of all ``arrays`` (float64 sums, chunked: no copy)."""
    n = 0
    s = np.zeros(arrays[0].shape[1])
    ss = np.zeros(arrays[0].shape[1])
    for a in arrays:
        for i in range(0, len(a), chunk):
            c = a[i : i + chunk].astype(np.float64)
            s += c.sum(0)
            ss += (c * c).sum(0)
            n += len(c)
    mean = s / n
    var = np.maximum(ss / n - mean * mean, 0.0)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def _dist(model: Embedder, after: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    out: torch.Tensor = torch.linalg.vector_norm(model(after) - model(before), dim=-1)
    return out


def fit(
    after: F32,
    tasks: F32,
    task_idx: npt.NDArray[np.int64],
    y: npt.ArrayLike,
    cfg: MetricConfig,
    seed: int,
) -> tuple[Embedder, dict[str, Any]]:
    """Train on rows ``after[i]`` whose task state is ``tasks[task_idx[i]]``; ``y`` = injected."""
    yb = np.asarray(y, dtype=bool)
    if len(yb) != len(after) or len(task_idx) != len(after):
        raise ValueError("after, task_idx and y must have the same length")
    att, cln = np.flatnonzero(yb), np.flatnonzero(~yb)
    if len(att) == 0 or len(cln) == 0:
        raise ValueError("need both attack and clean rows")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Embedder(after.shape[1], cfg)
    mean, sd = _stats(after, tasks[np.unique(task_idx)])
    model.mean.copy_(torch.from_numpy(mean))
    model.scale.copy_(torch.from_numpy(sd).clamp_min(1e-6))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    a_t, t_t = torch.from_numpy(after), torch.from_numpy(tasks)
    ti = torch.from_numpy(task_idx)
    history = []
    steps = 0
    model.train()
    for epoch in range(cfg.epochs):
        perm = rng.permutation(att)
        losses = []
        for k in range(0, len(perm), cfg.batch):
            pa = torch.from_numpy(perm[k : k + cfg.batch])
            pc = torch.from_numpy(rng.choice(cln, size=len(pa), replace=True))
            d_att = _dist(model, a_t[pa], t_t[ti[pa]])
            d_cln = _dist(model, a_t[pc], t_t[ti[pc]])
            loss = torch.relu(d_cln - d_att + cfg.margin).mean()
            opt.zero_grad(set_to_none=True)
            cast(Any, loss).backward()
            opt.step()
            losses.append(float(loss.detach()))
            steps += 1
        history.append({"epoch": epoch, "loss": float(np.mean(losses))})
    model.eval()
    info = {
        "config": asdict(cfg),
        "n_train": len(yb),
        "n_pos": len(att),
        "steps": steps,
        "history": history,
    }
    return model, info


@torch.no_grad()
def score(model: Embedder, after: F32, tasks: F32, task_idx: npt.NDArray[np.int64]) -> F32:
    """Drift distance for every row (the task embeddings are computed once)."""
    model.eval()
    n = MetricConfig().score_chunk
    emb_t = torch.cat([model(torch.from_numpy(tasks[i : i + n])) for i in range(0, len(tasks), n)])
    out = np.empty(len(after), np.float32)
    for i in range(0, len(after), n):
        e = model(torch.from_numpy(after[i : i + n]))
        out[i : i + n] = torch.linalg.vector_norm(
            e - emb_t[torch.from_numpy(task_idx[i : i + n])], dim=-1
        ).numpy()
    return out


def save(path: Path, model: Embedder) -> None:
    """Weights as plain arrays (no pickle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load(path: Path, cfg: MetricConfig) -> Embedder:
    with np.load(path) as z:
        state = {k: torch.from_numpy(z[k]) for k in z.files}
    model = Embedder(state["mean"].shape[0], cfg)
    model.load_state_dict(state)
    return model.eval()
