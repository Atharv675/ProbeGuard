"""Fetch third-party repos: code goes to ``third_party/``, heavy data to ``$PROBEGUARD_DATA_DIR``.

Layout produced:
    third_party/<Repo>/...                 code, notebooks, small text resources, LICENSE
    third_party/REPOS.lock.json            source URL + exact commit for every repo
    $DATA/raw/tasktracker/recreate_dataset index JSONs (~270 MB)
    $DATA/raw/tasktracker/datasets         TaskTracker's small text resources + downloaded sources
    $DATA/raw/tasktracker/config_files     sep_prompt.txt
    $DATA/raw/tasktracker/dataset_sampled  shipped model responses + regenerated data
    $DATA/raw/tasktracker/trained_probes   TaskTracker's released probe weights

DOWNLOADS (needs human approval): git clones from GitHub.
Usage:
    uv run python scripts/download_third_party.py                 # clone fresh into $DATA/raw/repos
    uv run python scripts/download_third_party.py --from-existing # reuse clones already there
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from probeguard.settings import RuntimeSettings  # noqa: E402

REPOS = {
    "TaskTracker": {"url": "https://github.com/microsoft/TaskTracker.git", "sparse": None},
    "BIPIA": {"url": "https://github.com/microsoft/BIPIA.git", "sparse": None},
    # AgentDojo: only the package source (suites as static text); its runs/ logs are huge.
    "agentdojo": {
        "url": "https://github.com/ethz-spylab/agentdojo.git",
        "sparse": ["src/agentdojo/", "LICENSE", "README.md"],
    },
}
MAX_CODE_FILE_BYTES = 2 * 1024 * 1024  # anything larger is data, not code
# TaskTracker paths (relative to the repo root) that are data, moved to $DATA.
TT_DATA_MOVES = {
    "task_tracker/dataset_creation/recreate_dataset": ("recreate_dataset", "*.json"),
    "task_tracker/dataset_creation/dataset_sampled": ("dataset_sampled", "*"),
    "trained_triplet_probes": ("trained_probes/triplet", "*"),
    "trained_linear_probes": ("trained_probes/linear", "*"),
}


def git(*args: str, cwd: Path | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def clone(name: str, spec: dict[str, object], dest: Path) -> None:
    url = str(spec["url"])
    sparse = spec["sparse"]
    if sparse:
        git("clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest))
        (dest / ".git" / "info" / "sparse-checkout").write_text(
            "\n".join(sparse) + "\n",  # type: ignore[arg-type]
            encoding="utf-8",
        )
        git("config", "core.sparseCheckoutCone", "false", cwd=dest)
        git("sparse-checkout", "reapply", cwd=dest)
    else:
        git("clone", "-q", "--depth", "1", url, str(dest))


def copy_code(src: Path, dst: Path, data_dirs: set[Path]) -> tuple[int, int]:
    """Copy src -> dst skipping .git, data dirs and large files. Returns (files, bytes)."""
    n = size = 0
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if rel.parts and rel.parts[0] == ".git":
            continue
        in_data_dir = any(rel == d or d in rel.parents for d in data_dirs)
        if in_data_dir and not (path.is_file() and path.suffix == ".ipynb"):  # keep notebooks
            continue
        if path.is_dir():
            continue
        if path.stat().st_size > MAX_CODE_FILE_BYTES:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        n += 1
        size += path.stat().st_size
    return n, size


def move_tasktracker_data(clone_dir: Path, data_root: Path) -> None:
    tt = data_root / "raw" / "tasktracker"
    for rel, (target, pattern) in TT_DATA_MOVES.items():
        src = clone_dir / rel
        if not src.exists():
            continue
        dst = tt / target
        dst.mkdir(parents=True, exist_ok=True)
        for item in src.glob(pattern):
            if item.suffix == ".ipynb":
                continue
            out = dst / item.name
            if out.exists():
                continue
            shutil.move(str(item), str(out))
    # small text resources + whatever the notebooks already downloaded
    ds_src = clone_dir / "task_tracker" / "dataset_creation" / "datasets"
    ds_dst = tt / "datasets"
    ds_dst.mkdir(parents=True, exist_ok=True)
    for item in ds_src.iterdir():
        out = ds_dst / item.name
        if not out.exists():
            shutil.move(str(item), str(out))
    cfg_dst = tt / "config_files"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    for item in (clone_dir / "task_tracker" / "dataset_creation" / "config_files").iterdir():
        shutil.copy2(item, cfg_dst / item.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-existing", action="store_true")
    args = ap.parse_args()
    data_root = RuntimeSettings().data_dir
    clones = data_root / "raw" / "repos"
    third = REPO_ROOT / "third_party"
    third.mkdir(exist_ok=True)
    lock: dict[str, dict[str, str]] = {}
    for name, spec in REPOS.items():
        clone_dir = clones / name
        if not args.from_existing:
            if clone_dir.exists():
                print(f"{clone_dir} exists; use --from-existing or remove it", file=sys.stderr)
                return 1
            clone_dir.parent.mkdir(parents=True, exist_ok=True)
            clone(name, spec, clone_dir)
        commit = git("rev-parse", "HEAD", cwd=clone_dir)
        data_dirs = {Path(p) for p in TT_DATA_MOVES} if name == "TaskTracker" else set()
        if name == "TaskTracker":
            data_dirs.add(Path("task_tracker/dataset_creation/datasets"))
        dst = third / name
        if dst.exists():
            shutil.rmtree(dst)
        n, size = copy_code(clone_dir, dst, data_dirs)
        if name == "TaskTracker":
            # small text resources are also kept with the code (they are part of the method)
            res = clone_dir / "task_tracker" / "dataset_creation" / "datasets"
            for f in res.glob("*.txt"):
                if f.stat().st_size <= MAX_CODE_FILE_BYTES:
                    out = dst / "task_tracker" / "dataset_creation" / "datasets" / f.name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, out)
            move_tasktracker_data(clone_dir, data_root)
        lock[name] = {"url": str(spec["url"]), "commit": commit}
        print(f"{name}: {n} code files, {size / 1e6:.1f} MB -> {dst}  (commit {commit[:10]})")
    (third / "REPOS.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
