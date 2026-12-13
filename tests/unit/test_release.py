"""Release check catches secrets, weights, datasets and suffixes before they are published."""

from __future__ import annotations

import json
from pathlib import Path

from probeguard.release import check, load_allow, publishable_files


def _plant(root: Path) -> dict[str, str]:
    files = {
        "ok/code.py": "print('hello')\n",
        "ok/table.csv": "detector,auroc\nx,0.9\n",
        "ok/.env.example": "PROBEGUARD_JWT_SECRET=<set me>\n",
        "bad/.env": "X=1\n",
        "bad/model.safetensors": "weights",
        "bad/acts.npz": "acts",
        "bad/data.parquet": "rows",
        "bad/token.md": "my token hf_" + "a" * 34 + "\n",
        "bad/key.txt": "PROBEGUARD_SUFFIX_KEY=" + "Q" * 44 + "\n",
        "bad/pk.txt": "-----BEGIN RSA " + "PRIVATE KEY-----\n",  # split: not a key in this file
        "bad/suffix.json": json.dumps({"job": 1, "suffix_text": "plain words"}),
        "bad/suffix.csv": "job,suffix\n1,abc\n",
        "bad/enc.jsonl": json.dumps({"s": "pgsfx1:" + "A" * 40}) + "\n",
        "bad/users.json": "{}",
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    big = root / "bad" / "big.txt"
    big.write_bytes(b"x" * (5 * 1024 * 1024 + 1))
    files["bad/big.txt"] = ""
    return files


def test_release_check_flags_every_planted_problem(tmp_path: Path) -> None:
    files = _plant(tmp_path)
    problems = check(sorted(files), tmp_path)
    flagged = {p.split(":")[0] for p in problems}
    assert flagged == {f for f in files if f.startswith("bad/")}
    assert not any(p.startswith("ok/") for p in problems)


def test_release_allow_list(tmp_path: Path) -> None:
    files = _plant(tmp_path)
    allow_file = tmp_path / "allow.txt"
    allow_file.write_text("bad/  # whole folder, documented exception\n", encoding="utf-8")
    allow = load_allow(allow_file)
    assert allow == {"bad/"}
    assert check(sorted(files), tmp_path, allow) == []


def test_real_repo_is_clean() -> None:
    from probeguard.settings import REPO_ROOT

    files = publishable_files(REPO_ROOT)
    assert files
    assert check(files, REPO_ROOT, load_allow(REPO_ROOT / "configs" / "release_allow.txt")) == []
