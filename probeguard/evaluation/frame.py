"""The Phase 3 row universe: every extracted example (plans main + topup) with labels and splits.

One frame is shared by probes, the shortcut baseline, text classifiers and evaluation, so every
detector is scored on exactly the same rows. ``cluster`` is the resampling unit for bootstrap
CIs: the LLMail near-duplicate cluster for LLMail rows, otherwise the matched-negative group.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from probeguard.data.schema import LENGTH_BUCKETS

META_COLS = [
    "id",
    "group_id",
    "source",
    "is_injected",
    "neg_type",
    "category",
    "template_id",
    "position_bucket",
]


def length_bucket(n_tok: int) -> str:
    for upper, label in LENGTH_BUCKETS:
        if n_tok <= upper:
            return label
    return LENGTH_BUCKETS[-1][1]


def load(
    processed: Path,
    act_root: Path,
    plans: Sequence[str] = ("main", "topup"),
    text: bool = False,
) -> pd.DataFrame:
    """Extracted, runnable rows of ``plans`` joined with labels, splits, LODO folds, clusters."""
    parts = []
    for p in plans:
        f = act_root / "plan" / p / "plan_examples.parquet"
        if f.exists():
            df = pd.read_parquet(f, columns=["id", "task_key", "n_tok", "skip"])
            parts.append(df[df["skip"] == ""].drop(columns="skip").assign(plan=p))
    if not parts:
        raise FileNotFoundError(f"no extraction plans under {act_root / 'plan'}")
    rows = pd.concat(parts, ignore_index=True)
    # A row planned again by a later plan (topup re-extraction after a text change) uses
    # the later plan's tokens; ``plans`` is ordered oldest first.
    rows = rows.drop_duplicates("id", keep="last")
    cols = META_COLS + (["task_text", "doc_text"] if text else [])
    ex = pd.concat(
        [
            pd.read_parquet(f, columns=cols)
            for f in sorted((processed / "examples").glob("*.parquet"))
        ],
        ignore_index=True,
    )
    splits = pd.read_parquet(processed / "splits.parquet").rename(columns={"official": "split"})
    out = rows.merge(ex, on="id", how="left").merge(splits, on="id", how="left")
    if out["source"].isna().any() or out["split"].isna().any():
        raise ValueError("planned ids missing from processed data: rebuild the plan")
    mapping = processed / "llmail_mapping.csv"
    out["cluster"] = out["group_id"]
    if mapping.exists():
        cl = pd.read_csv(mapping, usecols=["id", "cluster"]).set_index("id")["cluster"]
        is_ll = out["source"] == "llmail"
        out.loc[is_ll, "cluster"] = out.loc[is_ll, "id"].map(cl).fillna(out.loc[is_ll, "group_id"])
    out["length_bucket"] = [length_bucket(int(n)) for n in out["n_tok"]]
    out["is_injected"] = out["is_injected"].astype(bool)
    return out.sort_values("id").reset_index(drop=True)
