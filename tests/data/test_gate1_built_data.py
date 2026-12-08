"""GATE 1 checks on the REAL built data (``make data`` first). Run with ``make data-check``.

Proves on the actual outputs: no group crosses splits; held-out templates are absent from the
training splits (train + dev); no test example (by id, exact text or normalised text) is in any
training set (official or LODO); LLMail near-duplicates never straddle val/test; matched-negative
coverage >= 95% over ALL injected training examples; manifest checksums match the files on disk.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from probeguard.data import llmail_convert, splits
from probeguard.settings import RuntimeSettings

pytestmark = pytest.mark.data

OUT = RuntimeSettings().data_dir / "processed"
COLS = ["id", "group_id", "source", "is_injected", "neg_type", "template_id"]
FIT = list(splits.TRAINING_SPLITS)

if not (OUT / "manifest.json").exists():
    pytest.skip(f"no built data at {OUT}; run `make data`", allow_module_level=True)


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    parts = [
        pq.read_table(p, columns=COLS).to_pandas() for p in sorted(OUT.glob("examples/*.parquet"))
    ]
    m = pd.concat(parts, ignore_index=True)
    sp = pd.read_parquet(OUT / "splits.parquet")
    assert (sp["id"].to_numpy() == m["id"].to_numpy()).all(), "splits not aligned with examples"
    return m.join(sp.drop(columns="id"))


def _h(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).digest()


def doc_hashes(normalised: bool = False) -> Iterator[tuple[str, bytes]]:
    """(id, hash of doc_text); ``normalised``: lower-case, no punctuation, single spaces."""
    for p in sorted(OUT.glob("examples/*.parquet")):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=20_000, columns=["id", "doc_text"]):
            for i, d in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
                yield i, _h(llmail_convert.normalise(d) if normalised else d)


def test_ids_unique(meta: pd.DataFrame) -> None:
    assert meta["id"].is_unique


def test_no_group_crosses_official(meta: pd.DataFrame) -> None:
    assert splits.groups_crossing(meta, meta["official"]) == 0


@pytest.mark.parametrize("col", [f"lodo_{s}" for s in splits.LODO_SOURCES])
def test_no_group_crosses_lodo(meta: pd.DataFrame, col: str) -> None:
    if col not in meta:
        pytest.skip(f"{col} not built")
    assert splits.groups_crossing(meta, meta[col], ignore=["unused"]) == 0


def test_heldout_templates_absent_from_train(meta: pd.DataFrame) -> None:
    attacks = meta["is_injected"] & (meta["template_id"] != "")
    test_tpl = set(meta.loc[attacks & (meta["official"] == "test"), "template_id"])
    train_tpl = set(meta.loc[meta["official"].isin(FIT), "template_id"])
    assert not (test_tpl & train_tpl)
    for col in [c for c in meta if c.startswith("lodo_")]:
        lodo_train_tpl = set(meta.loc[meta[col].isin(FIT), "template_id"])
        assert not (test_tpl & lodo_train_tpl), col


def test_no_test_example_in_any_training_set(meta: pd.DataFrame) -> None:
    test_ids = set(meta.loc[meta["official"] == "test", "id"])
    for col in ["official"] + [c for c in meta if c.startswith("lodo_")]:
        train_ids = set(meta.loc[meta[col].isin(FIT), "id"])
        assert not (test_ids & train_ids), col
        # LODO training never uses another source's official test/val/excluded rows
        assert set(meta.loc[meta[col].isin(FIT), "official"]) <= set(FIT), col


@pytest.mark.parametrize("normalised", [False, True])
@pytest.mark.parametrize(("held", "fit"), [("test", FIT), ("dev", ["train"])])
def test_no_heldout_document_text_in_training(
    meta: pd.DataFrame, normalised: bool, held: str, fit: list[str]
) -> None:
    """No test document in train/dev, and no dev document in train (exact or normalised)."""
    official = dict(zip(meta["id"], meta["official"], strict=True))
    train: set[bytes] = set()
    other: dict[bytes, str] = {}
    for i, h in doc_hashes(normalised):
        s = official[i]
        if s in fit:
            train.add(h)
        elif s == held:
            other.setdefault(h, i)
    leaked = [other[h] for h in other.keys() & train]
    assert not leaked, f"{len(leaked)} {held} documents also in training, e.g. {leaked[:5]}"


def test_hard_negatives_never_train(meta: pd.DataFrame) -> None:
    hn = meta["source"] == "hard_negatives"
    assert not (meta.loc[hn, "official"] == "train").any()


def test_llmail_near_duplicates_do_not_straddle_val_test(meta: pd.DataFrame) -> None:
    ll = pq.read_table(OUT / "examples" / "llmail.parquet", columns=["id", "doc_text"]).to_pandas()
    split = ll["id"].map(dict(zip(meta["id"], meta["official"], strict=True)))
    keys: dict[str, set[str]] = {}
    for text, s in zip(ll["doc_text"], split, strict=True):
        for k in llmail_convert.near_dup_keys(text):
            keys.setdefault(k, set()).add(s)
    straddle = [k for k, v in keys.items() if len(v) > 1]
    assert not straddle, f"{len(straddle)} near-duplicate keys span splits, e.g. {straddle[:2]}"
    assert set(split) <= {"val", "test"}  # LLMail is evaluation-only


def test_dev_is_template_disjoint(meta: pd.DataFrame) -> None:
    def tpl(s: str) -> set[str]:
        return set(meta.loc[(meta.official == s) & (meta.template_id != ""), "template_id"])

    assert tpl("dev"), "dev split is empty"
    assert not (tpl("dev") & tpl("train"))
    assert not (tpl("dev") & tpl("test"))


def test_matched_negative_coverage(meta: pd.DataFrame) -> None:
    stats = json.loads((OUT / "stats.json").read_text("utf-8"))
    assert stats["matched_negative_coverage_train"] >= 0.95
    train_att = meta[meta.official.isin(FIT) & meta.is_injected]
    twins = meta[meta.neg_type.isin(["clean_twin", "lookalike"])]
    have = twins["id"].str.rsplit(":", n=1).str[0].value_counts()
    cov = (train_att["id"].map(have).fillna(0) >= 2).mean()
    assert cov >= 0.95, cov


def test_manifest_checksums() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text("utf-8"))
    for rel, digest in manifest["sha256"].items():
        h = hashlib.sha256()
        with (OUT / rel).open("rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        assert h.hexdigest() == digest, rel


def test_prevalence_mixes(meta: pd.DataFrame) -> None:
    inj = set(meta.loc[meta.is_injected, "id"])
    test = set(meta.loc[meta.official == "test", "id"])
    for f in sorted((OUT / "prevalence").rglob("p*_s*.txt")):
        ids = [x for x in Path(f).read_text("utf-8").split() if x]
        assert set(ids) <= test, f.name
        pct = int(f.name[1:].split("_")[0])
        n_att = sum(i in inj for i in ids)
        assert n_att >= 30, (f, n_att)
        assert abs(n_att / len(ids) - pct / 100) < 0.005, (f, n_att / len(ids))
