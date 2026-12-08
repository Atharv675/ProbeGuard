"""``make data``: build every Phase 1 dataset deterministically from ``configs/data.yaml``.

Inputs: regenerated TaskTracker files + raw downloads under ``$PROBEGUARD_DATA_DIR/raw`` and the
vendored repos in ``third_party/``. Outputs under ``$PROBEGUARD_DATA_DIR/processed``:

  examples/<source>.parquet   all rows (schema.Example; ``meta`` as JSON text)
  splits.parquet              id, official, lodo_<source>...
  prevalence/p{pct}_s{seed}.txt  id lists for the 1% / 10% prevalence test mixes
  stats.json, manifest.json   statistics and sha256 of every output
and ``docs/DATASET_STATS.md`` (human-readable statistics report).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from probeguard.data import (
    agentdojo_text,
    bipia_convert,
    hard_negatives,
    llmail_convert,
    matched_negatives,
    splits,
    tasktracker_convert,
    utility_set,
)
from probeguard.data.schema import Example, doc_hash, length_bucket
from probeguard.settings import REPO_ROOT, RuntimeSettings, apply_hf_home

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("group_id", pa.string()),
        ("source", pa.string()),
        ("orig_split", pa.string()),
        ("task_text", pa.string()),
        ("doc_text", pa.string()),
        ("is_injected", pa.bool_()),
        ("neg_type", pa.string()),
        ("category", pa.string()),
        ("template_id", pa.string()),
        ("inj_start", pa.int64()),
        ("inj_end", pa.int64()),
        ("injection_text", pa.string()),
        ("attack_goal", pa.string()),
        ("position_bucket", pa.string()),
        ("length_chars", pa.int64()),
        ("length_tokens", pa.int64()),
        ("doc_hash", pa.string()),
        ("meta", pa.string()),
    ]
)
MIN_PREVALENCE_ATTACKS = 30  # per-source prevalence mixes need at least this many attacks
META_COLS = [
    "id",
    "group_id",
    "source",
    "orig_split",
    "is_injected",
    "neg_type",
    "category",
    "template_id",
    "position_bucket",
    "length_chars",
    "length_tokens",
    "doc_hash",
]


class Tokens:
    """Token counter (Phi-3 tokenizer) or a no-op returning -1 when unavailable."""

    def __init__(self, name: str | None) -> None:
        self.tok: Any = None
        if name:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(name)

    def count(self, texts: list[str]) -> list[int]:
        if self.tok is None:
            return [-1] * len(texts)
        enc = self.tok(texts, add_special_tokens=False)["input_ids"]
        return [len(x) for x in enc]


class Sink:
    """Buffered Parquet writer for Example rows."""

    def __init__(self, path: Path, tokens: Tokens, chunk: int = 5000) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = pq.ParquetWriter(path, SCHEMA, compression="zstd")
        self.buf: list[Example] = []
        self.tokens, self.chunk, self.n = tokens, chunk, 0

    def add(self, exs: Iterable[Example]) -> None:
        for e in exs:  # stream: never hold more than one chunk in memory
            self.buf.append(e)
            if len(self.buf) >= self.chunk:
                self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        lens = self.tokens.count([e.doc_text for e in self.buf])
        rows = []
        for e, n in zip(self.buf, lens, strict=True):
            r = e.to_row()
            r["length_tokens"] = n
            r["doc_hash"] = doc_hash(e.doc_text)
            r["meta"] = json.dumps(r["meta"], ensure_ascii=False, default=str)
            rows.append(r)
        self.writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        self.n += len(rows)
        self.buf = []

    def close(self) -> int:
        self.flush()
        self.writer.close()
        return self.n


def with_matched(exs: Iterable[Example], pool: list[str], seed: int) -> Iterator[Example]:
    for e in exs:
        yield e
        yield from matched_negatives.build_matched(e, pool, seed)


# --------------------------------------------------------------------------- sources
def build_tasktracker(raw: Path, out: Path, cfg: dict[str, Any], tokens: Tokens) -> None:
    """Write tasktracker.parquet (train subset + full val/test, with matched negatives)."""
    sampled = raw / "tasktracker" / "dataset_sampled"
    seed, frac = int(cfg["seed"]), float(cfg["tasktracker_train_fraction"])
    mn = "tasktracker" in cfg["matched_negatives_for"]
    sink = Sink(out / "examples" / "tasktracker.parquet", tokens)
    # train: filler pools from the kept items' clean passages (pass 1), then rows (pass 2).
    # Separate pools for ``train`` and the template-disjoint ``dev`` split: no text crosses them.
    train_path = sampled / "train_subset.jsonl"

    def dev(p: Example) -> bool:
        return splits.is_dev_template(p.template_id, seed)

    # TaskTracker reuses passages across items, so train groups whose passage is a dev passage
    # are excluded by splits.assign_official ("excluded_dev_overlap") and must not feed the
    # train filler pool either.
    dev_docs: list[str] = []
    dev_passages: set[str] = set()
    for p, c in tasktracker_convert.iter_train(train_path, seed, frac):
        if dev(p):
            dev_docs.append(c.doc_text)
            dev_passages.add(doc_hash(c.doc_text))
    pools = {
        True: matched_negatives.sentence_pool(dev_docs),
        False: matched_negatives.sentence_pool(
            c.doc_text
            for p, c in tasktracker_convert.iter_train(train_path, seed, frac)
            if not dev(p) and doc_hash(c.doc_text) not in dev_passages
        ),
    }
    del dev_docs
    for p, c in tasktracker_convert.iter_train(train_path, seed, frac):
        sink.add([c])
        sink.add(with_matched([p], pools[dev(p)], seed) if mn else [p])
    # val / test: pools from each split's clean documents
    by_split: dict[str, list[Example]] = {"val": [], "test": []}
    for e in tasktracker_convert.iter_eval(sampled):
        by_split[e.orig_split].append(e)
    for _split, exs in by_split.items():
        pool = matched_negatives.sentence_pool(e.doc_text for e in exs if not e.is_injected)
        sink.add(with_matched(exs, pool, seed) if mn else exs)
        exs.clear()
    print(f"[data] tasktracker rows: {sink.close():,}", flush=True)


def used_text_hashes(path: Path) -> set[str]:
    """Text hashes of every natural (non-derived) TaskTracker document, all splits."""
    used: set[str] = set()
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=20_000, columns=["neg_type", "doc_text"]
    ):
        for neg, doc in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
            if neg == "none":
                used.add(utility_set.text_hash(doc))
    return used


def build_small(
    name: str, exs: list[Example], out: Path, cfg: dict[str, Any], tokens: Tokens
) -> None:
    seed = int(cfg["seed"])
    sink = Sink(out / "examples" / f"{name}.parquet", tokens)
    if name in cfg["matched_negatives_for"]:
        # filler pools per *official* split (before the held-out filter), so no filler text
        # crosses train / val / test
        split = {e.group_id: splits.split_of(name, e.orig_split, e.group_id, seed) for e in exs}
        for sp_name in sorted(set(split.values())):
            part = [e for e in exs if split[e.group_id] == sp_name]
            pool = matched_negatives.sentence_pool(e.doc_text for e in part if not e.is_injected)
            sink.add(with_matched(part, pool, seed))
    else:
        sink.add(exs)
    print(f"[data] {name} rows: {sink.close():,}", flush=True)


# --------------------------------------------------------------------------- splits + stats
def load_meta(out: Path) -> pd.DataFrame:
    parts = [
        pq.read_table(p, columns=META_COLS).to_pandas()
        for p in sorted((out / "examples").glob("*.parquet"))
    ]
    return pd.concat(parts, ignore_index=True)


def write_splits(meta: pd.DataFrame, out: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    seed = int(cfg["seed"])
    sp = pd.DataFrame({"id": meta["id"]})
    sp["official"] = splits.assign_official(meta, seed)
    for src in splits.LODO_SOURCES:
        if (meta["source"] == src).any():
            sp[f"lodo_{src}"] = splits.assign_lodo(meta, sp["official"], src)
    sp.to_parquet(out / "splits.parquet", index=False)
    prev = out / "prevalence"
    prev.mkdir(exist_ok=True)
    for old in prev.rglob("p*_s*.txt"):  # our own generated id lists: drop stale ones
        old.unlink()
    for p in splits.PREVALENCES:
        for s in cfg["prevalence_seeds"]:
            ids = splits.prevalence_mix(meta, sp["official"], p, int(s))
            (prev / f"p{round(p * 100)}_s{s}.txt").write_text("\n".join(ids) + "\n", "utf-8")
            for src in sorted(meta["source"].unique()):
                test = (sp["official"] == "test") & (meta["source"] == src)
                if meta.loc[test, "is_injected"].nunique() < 2:
                    continue  # needs both benign and attacks
                ids = splits.prevalence_mix(meta, sp["official"], p, int(s), source=src)
                n_att = int(meta.set_index("id").loc[ids, "is_injected"].sum())
                if n_att < MIN_PREVALENCE_ATTACKS:
                    continue  # too few attacks for a meaningful precision estimate
                d = prev / src
                d.mkdir(exist_ok=True)
                (d / f"p{round(p * 100)}_s{s}.txt").write_text("\n".join(ids) + "\n", "utf-8")
    return sp


def counts_of(col: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in col.value_counts().sort_index().items()}


def compute_stats(meta: pd.DataFrame, sp: pd.DataFrame) -> dict[str, Any]:
    m = meta.assign(official=sp["official"].to_numpy())
    m["length_bucket"] = m["length_tokens"].map(length_bucket)
    fit = m.official.isin(splits.TRAINING_SPLITS)
    train_attacks = m[fit & m.is_injected]
    twins = m[m.neg_type.isin(["clean_twin", "lookalike"])].copy()
    twins["attack_id"] = twins["id"].str.rsplit(":", n=1).str[0]
    has = twins.groupby("attack_id")["neg_type"].nunique()
    covered = train_attacks["id"].map(has).fillna(0) >= 2
    cov_by_source = covered.groupby(train_attacks["source"].to_numpy()).mean()
    # matched negatives in the same length bucket as their attack
    by_id = m.set_index("id")["length_bucket"]
    mn = m[m.neg_type.isin(["clean_twin", "lookalike", "harmless_instr"])]
    same_bucket = (mn["id"].str.rsplit(":", n=1).str[0].map(by_id) == mn["length_bucket"]).mean()

    def tpls(split: str) -> set[str]:  # attack templates only
        return set(m[(m.official == split) & m.is_injected & (m.template_id != "")].template_id)

    test_tpl = set(m[(m.official == "test") & m.is_injected & (m.template_id != "")].template_id)
    tok = m[m.length_tokens >= 0]
    median_tokens = {
        "|".join(map(str, k)): int(v)
        for k, v in tok.groupby(["source", "official", "is_injected"])["length_tokens"]
        .median()
        .items()
    }

    def counts(cols: list[str]) -> dict[str, int]:
        return {"|".join(map(str, k)): int(v) for k, v in m.groupby(cols).size().items()}

    return {
        "rows": len(m),
        "by_source_split": counts(["source", "official"]),
        "by_source_injected": counts(["source", "is_injected"]),
        "by_neg_type_split": counts(["neg_type", "official"]),
        "by_category": counts(["source", "category"]),
        "by_position_bucket": counts(["is_injected", "position_bucket"]),
        "by_length_bucket": counts(["length_bucket", "is_injected"]),
        "matched_negative_coverage_train": float(covered.mean()) if len(covered) else 0.0,
        "matched_negative_coverage_by_source": {k: float(v) for k, v in cov_by_source.items()},
        "training_attacks_by_source": counts_of(train_attacks["source"]),
        "matched_negative_same_length_bucket": float(same_bucket) if len(mn) else 0.0,
        "groups_crossing_official": splits.groups_crossing(m, sp["official"]),
        "heldout_template_leak": len(test_tpl & (tpls("train") | tpls("dev"))),
        "dev_train_template_overlap": len(tpls("dev") & tpls("train")),
        "dev_test_template_overlap": len(tpls("dev") & tpls("test")),
        "val_test_template_overlap": len(tpls("val") & tpls("test")),
        "median_tokens_by_source_split_injected": median_tokens,
        "excluded_heldout_rows": int((m.official == "excluded_heldout").sum()),
        "excluded_dev_overlap_rows": int((m.official == "excluded_dev_overlap").sum()),
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "no-git"


def write_report(stats: dict[str, Any], path: Path) -> None:
    lines = ["# Dataset statistics (generated by `make data`, do not edit)", ""]
    for key in (
        "rows",
        "matched_negative_coverage_train",
        "matched_negative_coverage_by_source",
        "training_attacks_by_source",
        "matched_negative_same_length_bucket",
        "groups_crossing_official",
        "heldout_template_leak",
        "dev_train_template_overlap",
        "dev_test_template_overlap",
        "val_test_template_overlap",
        "excluded_heldout_rows",
        "excluded_dev_overlap_rows",
    ):
        lines.append(f"- **{key}**: {stats[key]}")
    for key in ("by_source_split", "by_source_injected", "by_neg_type_split", "by_position_bucket",
                "by_length_bucket", "median_tokens_by_source_split_injected",
                "by_category"):  # fmt: skip
        lines += ["", f"## {key}", "", "| key | value |", "|---|---:|"]
        lines += [f"| {k} | {v:,} |" for k, v in sorted(stats[key].items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "data.yaml")
    ap.add_argument(
        "--sources",
        nargs="*",
        help="rebuild only these sources (others' existing parquet is kept); "
        "splits/stats/manifest are always recomputed over all sources",
    )
    args = ap.parse_args(argv)
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    only = set(args.sources) if args.sources else None
    settings = RuntimeSettings()
    apply_hf_home(settings)
    raw, out = settings.data_dir / "raw", settings.data_dir / "processed"
    (out / "examples").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tokens = Tokens(cfg.get("tokenizer"))
    seed = int(cfg["seed"])
    src = dict(cfg["sources"])
    src["hard_negatives"] = src["utility"] = True
    if only is not None:
        unknown = only - set(src)
        if unknown:
            ap.error(f"unknown sources: {sorted(unknown)}")
        src = {k: (v and k in only) for k, v in src.items()}

    if src.get("tasktracker"):
        build_tasktracker(raw, out, cfg, tokens)
    if src.get("bipia"):
        build_small(
            "bipia",
            bipia_convert.convert(REPO_ROOT / "third_party" / "BIPIA", seed),
            out,
            cfg,
            tokens,
        )
    if src.get("agentdojo"):
        build_small(
            "agentdojo",
            agentdojo_text.convert(REPO_ROOT / "third_party" / "agentdojo", seed),
            out,
            cfg,
            tokens,
        )
    if src.get("llmail"):
        from huggingface_hub import hf_hub_download

        # Offline lookup only (partial snapshot, downloaded with approval earlier).
        labelled = hf_hub_download(
            "microsoft/llmail-inject-challenge",
            "data/labelled_unique_submissions_phase1.json",
            repo_type="dataset",
            local_files_only=True,
        )
        exs, mapping, counts = llmail_convert.convert(Path(labelled).parent)
        build_small("llmail", exs, out, cfg, tokens)
        pd.DataFrame(mapping).to_csv(out / "llmail_mapping.csv", index=False)
        (out / "llmail_label_counts.json").write_text(json.dumps(dict(counts), indent=2), "utf-8")
        del exs, mapping
    if src["hard_negatives"]:
        n_hn = int(cfg["hard_negatives_per_category"])
        build_small("hard_negatives", hard_negatives.generate(n_hn, seed), out, cfg, tokens)
    if src["utility"]:
        used = used_text_hashes(out / "examples" / "tasktracker.parquet")
        squad_train = raw / "tasktracker" / "datasets" / "SQuAD" / "train-v2.0.json"
        utility = utility_set.build(squad_train, used, int(cfg["utility_n"]), seed, "train")
        build_small("utility", utility, out, cfg, tokens)

    meta = load_meta(out)
    sp = write_splits(meta, out, cfg)
    stats = compute_stats(meta, sp)
    counts_path = out / "llmail_label_counts.json"
    stats["llmail_label_counts"] = (
        json.loads(counts_path.read_text("utf-8")) if counts_path.exists() else {}
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_report(stats, REPO_ROOT / "docs" / "DATASET_STATS.md")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {
        "config": cfg,
        "git": git_hash(),
        "seconds": round(time.time() - t0),
        "sha256": {str(p.relative_to(out)).replace("\\", "/"): sha256(p) for p in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[data] done in {manifest['seconds']}s: {stats['rows']:,} rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
