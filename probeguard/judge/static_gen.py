"""Static-shape greedy generation for compiled accelerators (TPU / XLA), DECISIONS 2026-12-13.

Why this exists: Hugging Face ``generate`` grows the KV cache by one token per step, so every step
has a new tensor shape. On XLA each new shape triggers a full recompile, which makes generation
extremely slow. Here every step runs the SAME graph:

* the batch is padded to a fixed ``batch_size`` (dummy rows are dropped afterwards);
* prompts are left-padded to a length bucket ``P`` (a multiple of ``bucket``), and the token
  buffer is allocated once with length ``P + max_new_tokens``;
* each step is a full forward over the whole buffer (no KV cache). Causal attention means the
  empty future slots never influence the current position. The current index is a DEVICE
  tensor, so the graph does not change between steps;
* only the hidden state at the current index goes through the LM head (no ``[B, L, vocab]``
  logits).

So there is one compiled graph per (batch_size, bucket) pair. The cost is recomputing the prefix
at every step, which is acceptable for short judge generations (<= 256 new tokens, prompts
<= ~1k tokens).

Greedy decoding matches HF ``generate(do_sample=False)`` up to floating-point differences
between cached and uncached attention (tested on tiny models in tests/unit/test_static_gen.py).
Plain PyTorch: it also runs on CPU and CUDA.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

# Projections whose INPUT dimension is split under tensor parallelism (row-parallel); every other
# Linear has its OUTPUT dimension split (column-parallel). Names follow Phi-3 and Qwen2 in HF.
ROW_PARALLEL = ("o_proj", "down_proj")


def bucket_len(n: int, bucket: int) -> int:
    return max(bucket, -(-n // bucket) * bucket)


def eos_ids(model: Any, tok: Any) -> list[int]:
    """Every id that ends a reply: generation_config.eos_token_id (int or list) + tokenizer eos."""
    out: set[int] = set()
    cfg = getattr(model, "generation_config", None)
    e = getattr(cfg, "eos_token_id", None)
    out.update([e] if isinstance(e, int) else list(e or []))
    if getattr(tok, "eos_token_id", None) is not None:
        out.add(int(tok.eos_token_id))
    return sorted(out)


def tp_plan(model: Any) -> dict[str, tuple[str | None, ...]]:
    """Megatron-style tensor-parallel partition specs over one mesh axis named "model".

    Column-parallel Linear: weight [out, in] -> ("model", None), bias -> ("model",).
    Row-parallel Linear (o_proj, down_proj): weight -> (None, "model"), bias replicated.
    Embedding [vocab, hidden] -> (None, "model"). Norms and everything else stay replicated.
    Shared (tied) parameters keep the first spec found.
    """
    import torch.nn as nn

    plan: dict[str, tuple[str | None, ...]] = {}
    seen: set[int] = set()
    for name, mod in model.named_modules():
        specs: list[tuple[str, Any, tuple[str | None, ...]]] = []
        if isinstance(mod, nn.Linear):
            row = name.rsplit(".", 1)[-1] in ROW_PARALLEL
            specs.append(("weight", mod.weight, (None, "model") if row else ("model", None)))
            if mod.bias is not None and not row:
                specs.append(("bias", mod.bias, ("model",)))
        elif isinstance(mod, nn.Embedding):
            specs.append(("weight", mod.weight, (None, "model")))
        for pname, p, spec in specs:
            if id(p) not in seen:
                seen.add(id(p))
                plan[f"{name}.{pname}" if name else pname] = spec
    return plan


def static_greedy(
    model: Any,
    prompts: Sequence[Sequence[int]],
    *,
    pad_id: int,
    eos: Iterable[int],
    max_new_tokens: int,
    batch_size: int,
    bucket: int = 256,
    device: Any = None,
    sync: Callable[[], None] | None = None,
    check_every: int = 16,
) -> list[list[int]]:
    """Greedy continuations of ``prompts`` (token-id lists), in input order.

    Each continuation stops after the first eos token (included, as in HF generate). ``sync``
    is called after every step (``torch_xla``'s ``mark_step`` on XLA); every ``check_every``
    steps one small host read checks whether all rows have finished.
    """
    import torch

    if not prompts:
        return []
    dev = device if device is not None else next(model.parameters()).device
    decoder = model.get_decoder()
    head = model.get_output_embeddings()
    eos_t = torch.tensor(sorted(set(eos)), dtype=torch.long, device=dev)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: dict[int, list[int]] = {}
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        rows = [list(prompts[i]) for i in idx]
        rows += [rows[0]] * (batch_size - len(rows))  # static batch: dummy rows, dropped below
        p_len = bucket_len(max(len(r) for r in rows), bucket)
        total = p_len + max_new_tokens
        buf = torch.full((batch_size, total), pad_id, dtype=torch.long)
        mask = torch.zeros((batch_size, total), dtype=torch.long)
        for b, r in enumerate(rows):
            buf[b, p_len - len(r) : p_len] = torch.tensor(r, dtype=torch.long)
            mask[b, p_len - len(r) : p_len] = 1
        buf, mask = buf.to(dev), mask.to(dev)
        cur = torch.tensor([p_len - 1], dtype=torch.long, device=dev)
        done = torch.zeros(batch_size, dtype=torch.bool, device=dev)
        ones = torch.ones((batch_size, 1), dtype=torch.long, device=dev)
        pad = torch.full((batch_size,), pad_id, dtype=torch.long, device=dev)
        steps = 0
        with torch.no_grad():
            for steps in range(1, max_new_tokens + 1):
                pos = (mask.cumsum(-1) - 1).clamp(min=0)
                hidden = decoder(input_ids=buf, attention_mask=mask, position_ids=pos)
                last = hidden.last_hidden_state.index_select(1, cur).squeeze(1)
                nxt = head(last).argmax(-1)
                nxt = torch.where(done, pad, nxt)
                done = done | (nxt.unsqueeze(1) == eos_t.unsqueeze(0)).any(-1)
                cur = cur + 1
                buf = buf.index_copy(1, cur, nxt.unsqueeze(1))
                mask = mask.index_copy(1, cur, ones)
                if sync is not None:
                    sync()
                if steps % check_every == 0 and bool(done.all().item()):
                    break
        gen = buf[:, p_len : p_len + steps].cpu().tolist()
        eos_set = set(eos_t.cpu().tolist())
        for b, i in enumerate(idx):
            toks: list[int] = []
            for t in gen[b]:
                toks.append(int(t))
                if t in eos_set:
                    break
            out[i] = toks
    return [out[i] for i in range(len(prompts))]
