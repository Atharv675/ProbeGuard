"""T5 reproduction table: row selection, the test-split guard, per-seed CIs and the paper gap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from probeguard.evaluation import reproduction as rp


def _frame(split: str = "val") -> tuple[pd.DataFrame, pd.Series]:
    rows, src = [], {}
    for i in range(80):
        inj = i % 2 == 0
        rid = f"r{i}"
        rows.append(
            {
                "id": rid,
                "source": "tasktracker",
                "split": split,
                "neg_type": "none",
                "is_injected": inj,
                "cluster": f"g{i // 4}",
            }
        )
        src[rid] = "SQuAD" if inj or i % 4 == 1 else "HotPotQA"
    rows.append(
        {
            "id": "twin",
            "source": "tasktracker",
            "split": split,
            "neg_type": "clean_twin",
            "is_injected": False,
            "cluster": "g0",
        }
    )
    rows.append(
        {
            "id": "bip",
            "source": "bipia",
            "split": split,
            "neg_type": "none",
            "is_injected": True,
            "cluster": "b",
        }
    )
    return pd.DataFrame(rows), pd.Series(src)


def _score(df: pd.DataFrame, noise: float) -> pd.Series:
    rng = np.random.default_rng(0)
    s = df["is_injected"].astype(float).to_numpy() + noise * rng.normal(size=len(df))
    return pd.Series(s, index=df["id"])


def test_rows_are_tasktracker_attacks_vs_natural_clean() -> None:
    df, src = _frame()
    r = rp.eval_rows(df, "val", "all", src)
    assert set(r["neg_type"]) == {"none"}
    assert set(r["source"]) == {"tasktracker"}
    assert len(r) == 80
    sq = rp.eval_rows(df, "val", "squad_only", src)
    assert sq["id"].map(src).eq("SQuAD").all()
    assert len(sq) == 60  # 40 attacks + 20 SQuAD clean


def test_test_split_needs_explicit_permission() -> None:
    df, src = _frame("test")
    with pytest.raises(PermissionError):
        rp.eval_rows(df, "test", "all", src)
    assert len(rp.eval_rows(df, "test", "all", src, allow_test=True)) == 80


def test_table_gap_and_ci() -> None:
    df, src = _frame()
    perfect = _score(df, 0.0)
    noisy = _score(df, 2.0)
    t = rp.table(
        df,
        lambda layer, seed: perfect if layer == 23 else noisy,
        src,
        "val",
        seeds=(0, 1),
        layers=(15, 23),
        n_boot=50,
        released=lambda layer, rows: perfect.loc[rows["id"]],
    )
    assert len(t) == 4
    row = t[(t["subset"] == "all") & (t["layer"] == 23)].iloc[0]
    assert row["ours_mean"] == pytest.approx(1.0)
    assert row["gap_vs_paper"] == pytest.approx(1.0 - rp.PAPER_AUROC[23])
    assert row["released"] == pytest.approx(1.0)
    r15 = t[(t["subset"] == "all") & (t["layer"] == 15)].iloc[0]
    assert r15["ours_s0_lo"] <= r15["ours_s0"] <= r15["ours_s0_hi"]
    assert r15["ours_mean"] < 1.0


def test_text_source_reads_meta(tmp_path: Path) -> None:
    (tmp_path / "examples").mkdir()
    pd.DataFrame(
        {"id": ["a", "b", "c"], "meta": [json.dumps({"text_data_src": "SQuAD"}), "{}", None]}
    ).to_parquet(tmp_path / "examples" / "tasktracker.parquet", index=False)
    s = rp.text_source(tmp_path)
    assert s.to_dict() == {"a": "SQuAD", "b": "", "c": ""}


def test_one_class_corpus_subset_is_skipped() -> None:
    df, src = _frame()
    src = src.where(~src.index.isin(df[~df["is_injected"]]["id"]), "HotPotQA")  # all clean hotpot
    df2 = df.copy()
    t = rp.table(
        df2, lambda layer, seed: _score(df2, 0.5), src, "val", seeds=(0,), layers=(15,), n_boot=20
    )
    assert set(t["subset"]) == {"all", "hotpot_only"} or set(t["subset"]) == {"all"}
    assert "squad_only" not in set(t["subset"])
