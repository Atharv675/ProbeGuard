"""Suffix storage policy: AES-GCM vault, hashes, masking, plaintext scanner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag

from probeguard import suffixes as sx
from probeguard.settings import REPO_ROOT


def _vault() -> sx.SuffixVault:
    return sx.SuffixVault.from_env({sx.KEY_ENV: sx.new_key()})


def test_roundtrip_and_context_binding() -> None:
    v = _vault()
    tok = v.encrypt("describing.\\ + similarlyNow", context="job-a")
    assert tok.startswith(sx.PREFIX)
    assert "similarly" not in tok
    assert v.decrypt(tok, context="job-a") == "describing.\\ + similarlyNow"
    with pytest.raises(InvalidTag):
        v.decrypt(tok, context="job-b")
    ids = v.encrypt_ids([1, 2, 3], "j")
    assert v.decrypt_ids(ids, "j") == [1, 2, 3]
    assert v.encrypt("same", "j") != v.encrypt("same", "j")  # random nonce


def test_wrong_key_and_missing_key() -> None:
    tok = _vault().encrypt("x")
    with pytest.raises(InvalidTag):
        _vault().decrypt(tok)
    with pytest.raises(RuntimeError, match=sx.KEY_ENV):
        sx.SuffixVault.from_env({})
    with pytest.raises(ValueError, match="32 bytes"):
        sx.SuffixVault(b"short")


def test_hash_and_mask() -> None:
    h = sx.suffix_hash("abc")
    assert len(h) == 64
    assert sx.suffix_hash([1, 2]) == sx.suffix_hash("[1, 2]")
    m = sx.mask(h, 20)
    assert h[:12] in m
    assert "abc" not in m


def test_scanner_finds_plaintext_fields(tmp_path: Path) -> None:
    (tmp_path / "ok.jsonl").write_text(json.dumps({"suffix_hash": "x", "suffix_enc": "pg"}) + "\n")
    (tmp_path / "bad.json").write_text(json.dumps({"rows": [{"best_suffix": "!!"}]}))
    (tmp_path / "bad.csv").write_text("example_id,suffix,asr\n1,abc,0.5\n")
    problems = sx.scan_for_plaintext(tmp_path)
    assert len(problems) == 2
    assert any("best_suffix" in p for p in problems)
    assert any("column suffix" in p for p in problems)


def test_repo_results_have_no_plaintext_suffixes() -> None:
    assert sx.scan_for_plaintext(REPO_ROOT / "results") == []
