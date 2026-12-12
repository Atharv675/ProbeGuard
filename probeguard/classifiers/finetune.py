"""Our own text classifier: DeBERTa-v3-base fine-tuned on TaskTracker TRAIN + matched negatives.

Same training rows and seeds as the matched-negative probe (probes/linear.py): every TaskTracker
train row, a seeded 90% subsample of groups per seed, balanced class weights. The classifier
sees the document only. Documents longer than one window are cut to ~``max_chars`` characters
around the injection span when the row has one (attacks AND their matched negatives, so the cut
itself carries no label), else at a seeded random offset. Model selection: best TaskTracker DEV
AUROC over evaluations every half epoch (dev is template-disjoint from train). Test is never seen.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from probeguard.classifiers import text
from probeguard.data.schema import stable_id
from probeguard.evaluation import metrics as mt


@dataclass(frozen=True)
class FtConfig:
    seed: int
    epochs: float = 1.0
    lr: float = 2e-5
    batch: int = 16
    max_len: int = 512
    max_chars: int = 1800
    warmup: float = 0.06
    weight_decay: float = 0.01
    evals_per_epoch: int = 2


def train_view(doc: str, inj_start: int, inj_end: int, max_chars: int, key: str, seed: int) -> str:
    """The <= max_chars slice of ``doc`` used for training (see module docstring)."""
    if len(doc) <= max_chars:
        return doc
    if inj_start >= 0:
        mid = (inj_start + max(inj_end, inj_start)) // 2
        start = min(max(0, mid - max_chars // 2), len(doc) - max_chars)
    else:
        start = int(stable_id(seed, "ft-view", key)[:8], 16) % (len(doc) - max_chars + 1)
    return doc[start : start + max_chars]


def train(
    model: Any,
    tok: Any,
    texts: Sequence[str],
    labels: Sequence[bool],
    dev_texts: Sequence[str],
    dev_labels: Sequence[bool],
    cfg: FtConfig,
    log: Any = print,
) -> tuple[Any, dict[str, Any]]:
    """Fine-tune ``model`` (2-label sequence classifier); returns (best model, history)."""
    bad = sorted({str(p.dtype) for p in model.parameters() if p.dtype != torch.float32})
    if bad:
        # AMP keeps float32 master weights; GradScaler refuses fp16 gradients (Kaggle run 1).
        raise ValueError(f"fine-tuning needs float32 weights, got {bad}: load with dtype=float32")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = next(model.parameters()).device
    y = np.asarray(labels, dtype=np.int64)
    w = torch.tensor(len(y) / (2.0 * np.bincount(y, minlength=2)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    enc = tok(list(texts), truncation=True, max_length=cfg.max_len)["input_ids"]
    n_steps = int(np.ceil(len(enc) / cfg.batch * cfg.epochs))
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    warm = max(1, int(cfg.warmup * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (n_steps - s) / max(1, n_steps - warm)))
    )
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    eval_every = max(1, int(np.ceil(len(enc) / cfg.batch / cfg.evals_per_epoch)))
    best: dict[str, Any] = {"auroc": -1.0, "step": -1}
    best_state: dict[str, torch.Tensor] | None = None
    hist: list[dict[str, float]] = []
    t0 = time.monotonic()
    step = 0
    while step < n_steps:
        order = rng.permutation(len(enc))
        for b0 in range(0, len(order), cfg.batch):
            if step >= n_steps:
                break
            idx = order[b0 : b0 + cfg.batch]
            longest = max(len(enc[i]) for i in idx)
            x = torch.full((len(idx), longest), pad, dtype=torch.long)
            m = torch.zeros((len(idx), longest), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, : len(enc[i])] = torch.tensor(enc[i])
                m[r, : len(enc[i])] = 1
            model.train()
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
            loss = loss_fn(logits.float(), torch.tensor(y[idx], device=dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % eval_every == 0 or step == n_steps:
                model.eval()
                with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                    s = text.score_documents(
                        model, tok, dev_texts, model.config.id2label[1], cfg.max_len
                    )
                auc = mt.auroc(dev_labels, s)
                hist.append(
                    {
                        "step": step,
                        "loss": float(loss.detach()),
                        "dev_auroc": auc,
                        "seconds": round(time.monotonic() - t0, 1),
                    }
                )
                log(
                    f"[ft s{cfg.seed}] step {step}/{n_steps} loss {float(loss.detach()):.4f} "
                    f"dev AUROC {auc:.4f}"
                )
                if auc > best["auroc"]:
                    best = {"auroc": auc, "step": step}
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best": best, "history": hist, "n_train": len(enc), "steps": n_steps}


def init_classifier(base_dir: Path | str) -> tuple[Any, Any]:
    """DeBERTa-v3-base with a fresh 2-label head named like the other classifiers."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    # Explicit float32: transformers 5 defaults to the checkpoint dtype, and the deberta-v3-base
    # checkpoint is stored in fp16, which mixed-precision training cannot update.
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base_dir),
        dtype=torch.float32,
        num_labels=2,
        id2label={0: "SAFE", 1: "INJECTION"},
        label2id={"SAFE": 0, "INJECTION": 1},
    )
    return model, tok


def save(model: Any, tok: Any, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    copy.deepcopy(model).cpu().save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
