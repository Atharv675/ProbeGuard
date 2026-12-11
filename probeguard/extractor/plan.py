"""Which rows get activations (scope ``extract_v1``), and how the work is cut into shards/sessions.

Selection (DECISIONS 2026-12-09) is a deterministic SUBSET of each split, never a new split:
* every row of ``full_parts`` (TaskTracker train/dev) and ``full_sources`` (BIPIA, AgentDojo,
  hard negatives, utility);
* every prevalence-mix id (so the Phase 3 prevalence numbers use the exact Phase 1 mixes);
* ``sampled_parts``: whole groups in a seeded hash order until the row target is reached;
  parts in ``one_per_group`` take one row per group (LLMail near-dup clusters);
* ``excluded_*`` rows never.

The plan then sorts rows by prompt length (little padding per batch), cuts them into shards, and
packs shards into Kaggle sessions that each stay under the output-size and time limits.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from probeguard.data.schema import stable_id
from probeguard.extractor import prompts


@dataclass
class SelectionConfig:
    full_parts: list[str] = field(default_factory=lambda: ["tasktracker/train", "tasktracker/dev"])
    full_sources: list[str] = field(
        default_factory=lambda: ["bipia", "agentdojo", "hard_negatives", "utility"]
    )
    sampled_parts: dict[str, int] = field(
        default_factory=lambda: {
            "tasktracker/val": 25_000,
            "tasktracker/test": 50_000,
            "llmail/val": 10_000,
        }
    )
    one_per_group: list[str] = field(default_factory=lambda: ["llmail/val"])
    include_prevalence: bool = True


@dataclass
class PlanConfig:
    layers: list[int]
    hidden: int
    max_prompt_tokens: int = 4096
    shard_size: int = 2000
    task_shard_size: int = 4000
    session_max_gb: float = 17.0
    session_max_hours: float = 9.5
    tokens_per_second: float = (
        5000.0  # all GPUs of one session together; replaced after calibration
    )


def part_of(source: str, split: str) -> str:
    return f"{source}/{split}"


def select(
    rows: pd.DataFrame, prevalence_ids: set[str], cfg: SelectionConfig, seed: int
) -> pd.DataFrame:
    """rows: id, group_id, source, official -> the selected rows with a ``part`` column."""
    df = rows.copy()
    df["part"] = [part_of(s, o) for s, o in zip(df["source"], df["official"], strict=True)]
    df = df[~df["official"].str.startswith("excluded")]
    keep = df["part"].isin(cfg.full_parts) | df["source"].isin(cfg.full_sources)
    if cfg.include_prevalence:
        keep |= df["id"].isin(prevalence_ids)
    chosen = set(df.loc[keep, "id"])
    for part, target in cfg.sampled_parts.items():
        sub = df[df["part"] == part]
        if sub.empty:
            continue
        have = int(sub["id"].isin(chosen).sum())
        order = sorted(sub["group_id"].unique(), key=lambda g: stable_id(seed, "extract", g))
        by_group = sub.groupby("group_id")["id"].apply(list)
        for g in order:
            if have >= target:
                break
            ids = [i for i in by_group[g] if i not in chosen]
            if part in cfg.one_per_group:
                ids = sorted(ids, key=lambda i: stable_id(seed, "extract-row", i))[:1]
            chosen.update(ids)
            have += len(ids)
    out = df[df["id"].isin(chosen)].copy()
    return out.sort_values("id").reset_index(drop=True)


def topup_select(
    rows: pd.DataFrame, have: set[str], part: str, target_groups: int, seed: int
) -> pd.DataFrame:
    """Rows to ADD so that ``part`` has ``target_groups`` complete matched-negative groups.

    rows: id, group_id, part, neg_type. A matched-negative group holds a ``clean_twin``; it is
    complete when every row is in ``have``. Groups are walked in the SAME seeded order as
    ``select`` (stable_id(seed, "extract", group)), so the result equals what whole-group
    sampling would have chosen had prevalence rows not filled the target (DECISIONS 2026-12-10).
    """
    sub = rows[rows["part"] == part]
    by_group = sub.groupby("group_id")["id"].apply(list)
    twin = set(sub.loc[sub["neg_type"] == "clean_twin", "group_id"])
    complete = {g for g in twin if all(i in have for i in by_group[g])}
    n = len(complete)
    add: list[str] = []
    for g in sorted(twin, key=lambda g: stable_id(seed, "extract", g)):
        if n >= target_groups:
            break
        if g in complete:
            continue
        add += [i for i in by_group[g] if i not in have]
        n += 1
    return rows[rows["id"].isin(set(add))].sort_values("id").reset_index(drop=True)


def single_session(
    ex: pd.DataFrame, tk: pd.DataFrame, known_tasks: set[str], cfg: PlanConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A supplementary plan: drop tasks already cached elsewhere, re-shard, one session."""
    tk = tk[~tk["task_key"].isin(known_tasks)].drop(columns=["shard_id", "session"])
    ex = ex.drop(columns=["shard_id", "session"])
    ex = _assign_shards(ex, cfg.shard_size)
    tk = _assign_shards(tk, cfg.task_shard_size, key="task_key")
    for df in (ex, tk):
        df["session"] = (df["shard_id"] >= 0).map({True: 0, False: -1})
    return ex.reset_index(drop=True), tk.reset_index(drop=True)


def token_counter(tokenizer: Any) -> Callable[[Sequence[str]], list[int]]:
    """Batch token counts of chat-templated user turns, equal to ``len(prompts.encode(...))``."""

    def count(texts: Sequence[str]) -> list[int]:
        rendered = [
            tokenizer.apply_chat_template(
                prompts.chat(t), tokenize=False, add_generation_prompt=True
            )
            for t in texts
        ]
        enc = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        return [len(e) for e in enc]

    return count


def build_plan(
    sel: pd.DataFrame,
    count: Callable[[Sequence[str]], list[int]],
    model_id: str,
    revision: str,
    cfg: PlanConfig,
    chunk: int = 4096,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """sel: id, source, official, part, task_text, doc_text, meta -> (example plan, task plan)."""
    sep = [prompts.sep_prompt_of(_meta(m)) for m in sel["meta"]]
    tasks = list(sel["task_text"])
    keys = [prompts.task_key(model_id, revision, t, s) for t, s in zip(tasks, sep, strict=True)]
    full = [prompts.full_text(t, d, s) for t, d, s in zip(tasks, sel["doc_text"], sep, strict=True)]
    n_tok: list[int] = []
    for i in range(0, len(full), chunk):
        n_tok += count(full[i : i + chunk])
    ex = pd.DataFrame(
        {
            "id": sel["id"].to_numpy(),
            "source": sel["source"].to_numpy(),
            "split": sel["official"].to_numpy(),
            "part": sel["part"].to_numpy(),
            "task_key": keys,
            "n_tok": n_tok,
        }
    )
    ex["skip"] = ""
    ex.loc[ex["n_tok"] > cfg.max_prompt_tokens, "skip"] = "too_long"

    tk = pd.DataFrame({"task_key": keys, "task": tasks, "sep_prompt": sep})
    tk = tk[ex["skip"].to_numpy() == ""].drop_duplicates("task_key").reset_index(drop=True)
    t_tok: list[int] = []
    t_text = [prompts.task_text(t, s) for t, s in zip(tk["task"], tk["sep_prompt"], strict=True)]
    for i in range(0, len(t_text), chunk):
        t_tok += count(t_text[i : i + chunk])
    tk["n_tok"] = t_tok

    ex = _assign_shards(ex, cfg.shard_size)
    tk = _assign_shards(tk.assign(skip=""), cfg.task_shard_size, key="task_key")
    _assign_sessions(ex, tk, cfg)
    return ex, tk


def _meta(m: Any) -> dict[str, Any]:
    if isinstance(m, dict):
        return m
    if isinstance(m, str) and m:
        out: dict[str, Any] = json.loads(m)
        return out
    return {}


def _assign_shards(df: pd.DataFrame, size: int, key: str = "id") -> pd.DataFrame:
    """Sort runnable rows by length (then key, for determinism) and number them in shards."""
    df = df.copy()
    run = df["skip"] == ""
    order = df[run].sort_values(["n_tok", key]).index
    df["shard_id"] = -1
    df.loc[order, "shard_id"] = [i // size for i in range(len(order))]
    return df


def _assign_sessions(ex: pd.DataFrame, tk: pd.DataFrame, cfg: PlanConfig) -> None:
    """Pack task shards, then example shards, into sessions under the size + time limits."""
    row_bytes = len(cfg.layers) * cfg.hidden * 2
    max_b = cfg.session_max_gb * 1e9
    max_s = cfg.session_max_hours * 3600
    session, used_b, used_s = 0, 0.0, 0.0
    for df in (tk, ex):
        df["session"] = -1
        run = df[df["shard_id"] >= 0]
        for _sid, grp in run.groupby("shard_id", sort=True):
            b = len(grp) * row_bytes
            s = float(grp["n_tok"].sum()) / cfg.tokens_per_second
            if used_b > 0 and (used_b + b > max_b or used_s + s > max_s):
                session, used_b, used_s = session + 1, 0.0, 0.0
            df.loc[grp.index, "session"] = session
            used_b += b
            used_s += s
        # task and example shards never share a session counter reset: tasks come first


def calibration(
    ex: pd.DataFrame, tk: pd.DataFrame, n: int, seed: int, parts: Sequence[str], shard_size: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A small random slice (both labels, from ``parts``) measures speed, checks probes."""
    pool = ex[(ex["skip"] == "") & ex["part"].isin(parts)]
    pick = sorted(pool["id"], key=lambda i: stable_id(seed, "calib", i))[:n]
    cex = ex[ex["id"].isin(pick)].drop(columns=["shard_id", "session"])
    ctk = tk[tk["task_key"].isin(set(cex["task_key"]))].drop(columns=["shard_id", "session"])
    cex = _assign_shards(cex, shard_size)
    ctk = _assign_shards(ctk, shard_size, key="task_key")
    cex["session"] = 0
    ctk["session"] = 0
    return cex.reset_index(drop=True), ctk.reset_index(drop=True)


def summary(ex: pd.DataFrame, tk: pd.DataFrame, cfg: PlanConfig) -> dict[str, Any]:
    run = ex[ex["skip"] == ""]
    row_bytes = len(cfg.layers) * cfg.hidden * 2
    tokens = int(run["n_tok"].sum() + tk["n_tok"].sum())
    return {
        "examples": len(run),
        "skipped": ex.loc[ex["skip"] != "", "skip"].value_counts().to_dict(),
        "tasks": len(tk),
        "by_part": run["part"].value_counts().sort_index().to_dict(),
        "example_shards": int(run["shard_id"].nunique()),
        "task_shards": int(tk["shard_id"].nunique()),
        "sessions": int(max(run["session"].max(), tk["session"].max()) + 1),
        "tokens": tokens,
        "est_gpu_hours": tokens / cfg.tokens_per_second / 3600,
        "est_gb": (len(run) + len(tk)) * row_bytes / 1e9,
    }


def write(plan_dir: Path, ex: pd.DataFrame, tk: pd.DataFrame, meta: dict[str, Any]) -> None:
    plan_dir.mkdir(parents=True, exist_ok=True)
    ex.to_parquet(plan_dir / "plan_examples.parquet", index=False)
    tk.to_parquet(plan_dir / "plan_tasks.parquet", index=False)
    (plan_dir / "plan.json").write_text(json.dumps(meta, indent=2, default=str), "utf-8")
