from __future__ import annotations

import json
from pathlib import Path

import pytest

from probeguard.data import hotpot_mirror, shims, tasktracker_regen


def test_hotpot_row_to_original_layout() -> None:
    row = {
        "id": "x1",
        "question": "Q?",
        "answer": "A",
        "type": "bridge",
        "level": "easy",
        "supporting_facts": {"title": ["T1"], "sent_id": [0]},
        "context": {"title": ["T1", "T2"], "sentences": [["s1", "s2"], ["s3"]]},
    }
    item = hotpot_mirror.to_original(row)
    assert item["context"] == [["T1", ["s1", "s2"]], ["T2", ["s3"]]]
    assert item["supporting_facts"] == [["T1", 0]]
    assert item["_id"] == "x1"


def test_write_json_array_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "a.json"
    n = hotpot_mirror.write_json_array(iter([{"a": 1}, {"b": [2, 3]}]), out)
    assert n == 2
    assert json.loads(out.read_text(encoding="utf-8")) == [{"a": 1}, {"b": [2, 3]}]
    assert hotpot_mirror.write_json_array(iter([]), out) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == []


def test_parquet_files_by_split_picks_default_config() -> None:
    files = [
        "default/train/0000.parquet",
        "default/train/0001.parquet",
        "default/test/0000.parquet",
        "other/train/0000.parquet",
        "README.md",
    ]
    got = shims.parquet_files_by_split(files)
    assert got == {
        "train": ["default/train/0000.parquet", "default/train/0001.parquet"],
        "test": ["default/test/0000.parquet"],
    }
    with pytest.raises(FileNotFoundError):
        shims.parquet_files_by_split(["README.md"])


def test_split_column_and_row_access() -> None:
    s = shims.Split([{"q": "a", "n": 1}, {"q": "b", "n": 2}])
    assert s["q"] == ["a", "b"]
    assert s[1] == {"q": "b", "n": 2}
    assert len(s) == 2
    assert [r["n"] for r in s] == [1, 2]


def test_patch_cell_drops_disk3_env_only() -> None:
    src = "import os\nos.environ['HF_HOME'] = '/disk3/'\nos.environ['X'] = 'keep'\nprint(1)"
    assert tasktracker_regen.patch_cell(src) == "import os\nos.environ['X'] = 'keep'\nprint(1)"


def test_install_registers_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    for name in ("wget", "requests", "datasets"):  # restored automatically after the test
        if name in sys.modules:
            monkeypatch.setitem(sys.modules, name, sys.modules[name])
        else:
            monkeypatch.delitem(sys.modules, name, raising=False)
            monkeypatch.setitem(sys.modules, name, None)  # placeholder, removed on undo
    shims.install()
    assert sys.modules["wget"].download is shims.wget_download  # type: ignore[attr-defined]
    assert sys.modules["datasets"].load_dataset is shims.load_dataset  # type: ignore[attr-defined]
