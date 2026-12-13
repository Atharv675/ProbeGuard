"""Release check (BRIEF Phase 10 / GATE 10): nothing secret or heavy goes into the public repo.

``make release-check`` checks every file git would publish: tracked files plus untracked files
that are not ignored (they would go in with the next ``git add``). Git is only read
(``git ls-files``). It fails on:

* **secrets**: .env files, private keys, users files, Hugging Face / AWS / GitHub tokens, a
  non-empty PROBEGUARD_SUFFIX_KEY / PROBEGUARD_JWT_SECRET assignment;
* **weights, activations, datasets**: .safetensors .bin .pt .pth .ckpt .onnx .gguf .h5 .npz .npy
  .parquet .arrow, and any file over 5 MB;
* **suffixes**: plaintext-suffix fields or columns (``probeguard.suffixes``), and ENCRYPTED
  suffix tokens (``pgsfx1:``). Encrypted suffixes are fine on the data drive but are not
  published: a key could leak later.

Documented exceptions live in ``configs/release_allow.txt`` (one path per line, with a reason
after ``#``).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from probeguard.settings import REPO_ROOT
from probeguard.suffixes import FORBIDDEN_KEYS, forbidden_keys

HEAVY_EXT = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf", ".h5", ".npz",
             ".npy", ".parquet", ".arrow", ".memmap"}  # fmt: skip
MAX_BYTES = 5 * 1024 * 1024
SECRET_NAMES = re.compile(r"(^|/)(\.env(\..+)?|local\.env|users\.json|id_rsa|.*\.pem|.*\.key)$")
SECRET_TEXT = [
    ("huggingface token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("suffix key value", re.compile(r"PROBEGUARD_SUFFIX_KEY\s*[=:]\s*['\"]?[A-Za-z0-9+/_-]{16,}")),
    ("jwt secret value", re.compile(r"PROBEGUARD_JWT_SECRET\s*[=:]\s*['\"]?[^\s'\"<]{16,}")),
]
ENC_SUFFIX = re.compile(r"pgsfx1:[A-Za-z0-9+/=_-]{16,}")
TEXT_EXT = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".yaml", ".yml", ".toml", ".ts",
            ".tsx", ".js", ".css", ".html", ".cfg", ".ini", ".conf", ".example", ".sh", ".ipynb",
            ""}  # fmt: skip


def publishable_files(root: Path = REPO_ROOT) -> list[str]:
    """Tracked + untracked-not-ignored paths (read-only git)."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, capture_output=True, check=True,
    ).stdout  # fmt: skip
    return sorted({p for p in out.decode("utf-8").split("\0") if p})


def load_allow(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {ln.split("#", 1)[0].strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.split("#", 1)[0].strip()}  # fmt: skip


def check(paths: Iterable[str], root: Path, allow: set[str] | None = None) -> list[str]:
    """Problems as 'path: reason' strings (empty = clean)."""
    allow = allow or set()
    problems: list[str] = []
    for rel in paths:
        if rel in allow or any(
            rel.startswith(a.rstrip("/") + "/") for a in allow if a.endswith("/")
        ):
            continue
        p = root / rel
        if not p.is_file():
            continue
        name = rel.replace("\\", "/")
        ext = p.suffix.lower()
        if SECRET_NAMES.search(name) and not name.endswith(".env.example"):
            problems.append(f"{rel}: secrets file")
            continue
        if ext in HEAVY_EXT:
            problems.append(f"{rel}: weights / activations / dataset file ({ext})")
            continue
        size = p.stat().st_size
        if size > MAX_BYTES:
            problems.append(f"{rel}: {size / 1e6:.1f} MB (> 5 MB)")
            continue
        if ext not in TEXT_EXT:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for label, rx in SECRET_TEXT:
            if rx.search(text):
                problems.append(f"{rel}: {label}")
        if ENC_SUFFIX.search(text):
            problems.append(f"{rel}: encrypted suffix token (keep on the data drive)")
        problems += _suffix_fields(rel, ext, text)
    return problems


def _suffix_fields(rel: str, ext: str, text: str) -> list[str]:
    if ext == ".csv":
        header = text.splitlines()[0] if text else ""
        cols = {c.strip().strip('"').lower() for c in header.split(",")}
        return [f"{rel}: suffix column {c}" for c in sorted(cols & FORBIDDEN_KEYS)]
    if ext not in {".json", ".jsonl"}:
        return []
    try:
        docs = ([json.loads(x) for x in text.splitlines() if x.strip()] if ext == ".jsonl"
                else [json.loads(text)])  # fmt: skip
    except json.JSONDecodeError:
        return []
    return [f"{rel}: suffix field {k}" for d in docs for k in forbidden_keys(d)]


def main(argv: list[str]) -> int:
    allow = load_allow(REPO_ROOT / "configs" / "release_allow.txt")
    files = publishable_files()
    problems = check(files, REPO_ROOT, allow)
    print(f"[release-check] {len(files)} publishable files, {len(allow)} allow-listed paths")
    for line in problems:
        print("  FAIL", line)
    print("[release-check] " + ("CLEAN" if not problems else f"{len(problems)} problem(s)"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
