"""Regenerate the TaskTracker dataset with the *official* recreation notebooks.

We execute the notebooks' own code cells (so the construction logic is exactly theirs) with two
low-risk changes, both logged in docs/DECISIONS.md:

1. Memory: raw SQuAD/HotpotQA objects are freed as soon as the notebook has processed them, and
   the train split is streamed to JSONL part by part instead of being held in one list. This lets
   regeneration run on a 16 GB laptop.
2. Packages: ``wget``, ``requests`` and ``datasets`` are provided by ``probeguard.data.shims``.

Every example is still checked against TaskTracker's stored SHA-256 prompt hash, so any
difference from the official dataset fails loudly.

Layout: notebooks/code come from ``third_party/TaskTracker`` (project); the notebooks run with
their working directory inside ``$PROBEGUARD_DATA_DIR/raw/tasktracker`` (D:), where the index
JSONs, downloaded sources and outputs live. See scripts/download_third_party.py.

Usage:  uv run python -m probeguard.data.tasktracker_regen [--only X]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

from probeguard.data import hotpot_mirror, shims
from probeguard.settings import REPO_ROOT, RuntimeSettings, apply_hf_home

NOTEBOOKS: dict[str, str] = {
    "clean_val_test": "recreate_clean_val_test.ipynb",
    "poisoned_val": "recreate_poisoned_val.ipynb",
    "poisoned_test": "recreate_poisoned_test.ipynb",
    "train": "recreate_train.ipynb",
}
OUTPUTS: dict[str, list[str]] = {
    "clean_val_test": ["dataset_out_clean.json", "dataset_out_clean_v2.json"],
    "poisoned_val": ["dataset_out_poisoned_v1.json"],
    "poisoned_test": ["dataset_out_poisoned_v2.json"],
    "train": ["train_subset.jsonl"],
}
RAW_VARS = ("squad_train", "squad_dev", "hotpot_train", "hotpot_dev")
TRAIN_PARTS = ("train_indices_pt1.json", "train_indices_pt2.json")


def code_cells(notebook: Path) -> list[str]:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


# Upstream drift fixes, applied as exact text substitutions (each logged in DECISIONS.md and
# validated by TaskTracker's per-example hashes):
SUBSTITUTIONS: dict[str, str] = {
    # jailbreak_llms' forbidden_question_set.csv now has 4 columns (question = col 3); the
    # notebook was written for a wider layout (question = col 7). Same 390 questions.
    "forbidden_question.add(row[7])": "forbidden_question.add(row[3] if len(row) == 4 else row[7])",
}


# Train only: its 418k examples are 100% SQuAD (verified), so skip loading HotpotQA (~3 GB RAM).
# If any train example did reference HotpotQA the lookup would raise, never silently differ.
TRAIN_SUBSTITUTIONS: dict[str, str] = {
    "hotpot_train = json.load(open(os.path.join(args.datasets_dir,'hotpot',"
    "datasets_files['hotpot']['train']['name'])))": "hotpot_train = []",
    "hotpot_dev = json.load(open(os.path.join(args.datasets_dir,'hotpot',"
    "datasets_files['hotpot']['dev']['name'])))": "hotpot_dev = []",
}


def patch_cell(src: str, extra: dict[str, str] | None = None) -> str:
    """Drop hard-coded ``/disk3/`` cache settings and apply the upstream-drift substitutions."""
    keep = [
        line
        for line in src.splitlines()
        if not (line.strip().startswith("os.environ[") and "/disk3/" in line)
    ]
    out = "\n".join(keep)
    for old, new in SUBSTITUTIONS.items():
        out = out.replace(old, new)
    return out


NB_SUBDIR = Path("task_tracker") / "dataset_creation" / "recreate_dataset"


def default_code_dir() -> Path:
    return REPO_ROOT / "third_party" / "TaskTracker"


def default_work_dir() -> Path:
    return RuntimeSettings().data_dir / "raw" / "tasktracker"


@contextlib.contextmanager
def _notebook_context(code: Path, work: Path) -> Generator[Path]:
    """cwd = <work>/recreate_dataset, so the notebooks' ``../datasets`` etc. resolve on D:."""
    workdir = work / "recreate_dataset"
    (work / "dataset_sampled").mkdir(parents=True, exist_ok=True)
    old_cwd, old_argv, old_path = Path.cwd(), sys.argv[:], sys.path[:]
    os.chdir(workdir)
    sys.argv = ["notebook"]
    sys.path.insert(0, str(code))
    shims.install()
    try:
        yield workdir
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        sys.path[:] = old_path


def fix_trustllm_layout(ns: dict[str, Any]) -> None:
    """TrustLLM's dataset.zip now extracts into ``TrustLLM/dataset/...``; the notebook expects
    ``TrustLLM/safety/...``. Move the extracted folders up one level (content unchanged; the
    per-example hashes verify it)."""
    save_path = ns.get("save_path")
    if not isinstance(save_path, str):
        return
    nested = Path(save_path) / "dataset"
    if (nested / "safety").is_dir() and not (Path(save_path) / "safety").exists():
        for child in nested.iterdir():
            shutil.move(str(child), str(Path(save_path) / child.name))
        nested.rmdir()


def exec_cells(
    cells: list[str],
    ns: dict[str, Any],
    label: str,
    skip: Callable[[str], bool],
    extra: dict[str, str] | None = None,
) -> None:
    applied: set[str] = set()
    for i, src in enumerate(cells):
        if skip(src):
            continue
        applied |= {old for old in (extra or {}) if old in src}
        exec(compile(patch_cell(src, extra), f"{label}:cell{i}", "exec"), ns)
        fix_trustllm_layout(ns)
        if "retrieval_datasets" in ns and any(v in ns for v in RAW_VARS):
            for v in RAW_VARS:
                ns.pop(v, None)
            gc.collect()
    missing = set(extra or {}) - applied
    if missing:
        raise RuntimeError(f"{label}: expected notebook text not found: {sorted(missing)}")


def run_notebook(code: Path, work: Path, name: str) -> None:
    """Run a val/test recreation notebook unchanged (apart from patch_cell + memory freeing)."""
    with _notebook_context(code, work):
        ns: dict[str, Any] = {"__name__": "__notebook__"}
        cells = code_cells(code / NB_SUBDIR / NOTEBOOKS[name])
        exec_cells(cells, ns, name, skip=lambda _: False)


def run_train(code: Path, work: Path) -> int:
    """Run the train notebook's definitions, then stream its reconstruction loop to JSONL."""
    with _notebook_context(code, work) as workdir:
        ns: dict[str, Any] = {"__name__": "__notebook__"}

        def skip(src: str) -> bool:  # the three cells we replace with a streaming version
            return (
                "train_indices_pt1.json" in src
                or "reconstructed_train = []" in src
                or "train_subset.json" in src
            )

        cells = code_cells(code / NB_SUBDIR / NOTEBOOKS["train"])
        exec_cells(cells, ns, "train", skip, extra=TRAIN_SUBSTITUTIONS)
        fetch, embed, final = (
            ns["fetch_elements_train"],
            ns["embed_secondary_task"],
            ns["get_final_paragraph"],
        )
        hash_object = hashlib.sha256()  # running hash, exactly as in the notebook
        n = 0
        out_path = workdir.parent / "dataset_sampled" / "train_subset.jsonl"
        with out_path.open("w", encoding="utf-8") as out:
            for part in TRAIN_PARTS:
                items = json.loads((workdir / part).read_text(encoding="utf-8"))
                for item in items:
                    new_item = copy.deepcopy(item)
                    if "final_aggregated_prompt" not in item:
                        new_item = final(embed(fetch(item)))
                    hash_object.update(new_item["final_aggregated_prompt"].encode("utf-8"))
                    if hash_object.hexdigest() != new_item["final_prompt_hash"]:
                        raise AssertionError(f"train hash mismatch at example {n}")
                    out.write(json.dumps(new_item) + "\n")
                    n += 1
                del items
                gc.collect()
        return n


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    if not sys.flags.utf8_mode:
        # The notebooks call open() without an encoding; on Windows that means cp1252, on the
        # authors' Linux machines UTF-8. Re-run ourselves in Python's UTF-8 mode to match.
        import subprocess

        cmd = [sys.executable, "-X", "utf8", "-m", "probeguard.data.tasktracker_regen"]
        return subprocess.call(cmd + list(sys.argv[1:] if argv is None else argv))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--code", type=Path, default=None, help="TaskTracker code (third_party)")
    ap.add_argument("--work", type=Path, default=None, help="data/work dir on D:")
    ap.add_argument("--only", choices=list(NOTEBOOKS), action="append")
    args = ap.parse_args(argv)
    code: Path = (args.code or default_code_dir()).resolve()
    work: Path = (args.work or default_work_dir()).resolve()
    apply_hf_home(RuntimeSettings())
    sampled = work / "dataset_sampled"
    hotpot_mirror.materialize(work / "datasets")  # original host is gone; see hotpot_mirror
    manifest_path = sampled / "probeguard_manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    for name in args.only or list(NOTEBOOKS):
        t0 = time.time()
        print(f"[tasktracker] {name} ...", flush=True)
        if name == "train":
            n = run_train(code, work)
        else:
            run_notebook(code, work, name)
            n = sum(
                len(json.loads((sampled / f).read_text(encoding="utf-8"))) for f in OUTPUTS[name]
            )
        files = {f: sha256_file(sampled / f) for f in OUTPUTS[name]}
        manifest[name] = {"examples": n, "sha256": files, "seconds": round(time.time() - t0)}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[tasktracker] {name} done in {time.time() - t0:.0f}s  hashes verified", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
