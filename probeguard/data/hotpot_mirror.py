"""Rebuild HotpotQA's original JSON files from the Hugging Face copy.

The original host (curtis.ml.cmu.edu) no longer resolves (checked 2026-12-07). TaskTracker's
notebooks expect ``hotpot/hotpot_train_v1.1.json`` and ``hotpot/hotpot_dev_fullwiki_v1.json``
in the original layout. We rebuild them from ``hotpotqa/hotpot_qa`` (CC BY-SA 4.0), streaming
row batches so memory stays low. TaskTracker's per-example SHA-256 checks then prove the
passages are identical to the ones TaskTracker used.

DOWNLOAD (approved 2026-12-07): about 360 MB of Parquet into HF_HOME (D:/hf-cache).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HF_REPO = "hotpotqa/hotpot_qa"
FILES = {
    # original file name: parquet shards on the Hub (main branch)
    "hotpot_train_v1.1.json": [
        "distractor/train-00000-of-00002.parquet",
        "distractor/train-00001-of-00002.parquet",
    ],
    "hotpot_dev_fullwiki_v1.json": ["fullwiki/validation-00000-of-00001.parquet"],
}


def to_original(row: dict[str, Any]) -> dict[str, Any]:
    """HF row -> original HotpotQA JSON item (``context`` as ``[[title, [sentences]], ...]``)."""
    ctx = row["context"]
    sf = row.get("supporting_facts") or {"title": [], "sent_id": []}
    return {
        "_id": row["id"],
        "answer": row["answer"],
        "question": row["question"],
        "supporting_facts": [list(p) for p in zip(sf["title"], sf["sent_id"], strict=True)],
        "context": [[t, list(s)] for t, s in zip(ctx["title"], ctx["sentences"], strict=True)],
        "type": row.get("type"),
        "level": row.get("level"),
    }


def _rows(paths: list[Path]) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=2000):
            yield from batch.to_pylist()


def write_json_array(items: Iterator[dict[str, Any]], out: Path) -> int:
    """Stream ``items`` into ``out`` as one JSON array; return the count."""
    tmp = out.with_suffix(out.suffix + ".part")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write("[")
        for item in items:
            if n:
                fh.write(", ")
            fh.write(json.dumps(item))
            n += 1
        fh.write("]")
    tmp.replace(out)
    return n


def materialize(datasets_dir: Path) -> dict[str, int]:
    """Create the two original HotpotQA JSON files under ``datasets_dir/hotpot`` if missing."""
    from huggingface_hub import hf_hub_download

    out_dir = datasets_dir / "hotpot"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name, shards in FILES.items():
        out = out_dir / name
        if out.exists():
            continue
        paths = [Path(hf_hub_download(HF_REPO, s, repo_type="dataset")) for s in shards]
        counts[name] = write_json_array((to_original(r) for r in _rows(paths)), out)
        print(f"[hotpot] wrote {out} ({counts[name]:,} items)", flush=True)
    return counts


if __name__ == "__main__":
    from probeguard.settings import RuntimeSettings, apply_hf_home

    s = RuntimeSettings()
    apply_hf_home(s)
    materialize(s.data_dir / "raw" / "tasktracker" / "datasets")
