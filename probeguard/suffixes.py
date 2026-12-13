"""Suffix storage policy (BRIEF section 5.2; DECISIONS 2026-12-12).

Raw optimised suffixes are never stored in plain text and never published:

* at rest they are AES-256-GCM encrypted (:class:`SuffixVault`); the key comes from the
  environment variable ``PROBEGUARD_SUFFIX_KEY`` (url-safe base64 of 32 bytes), which on Kaggle is
  set from a Kaggle secret and is never written to disk or to the repo;
* shared tables carry only :func:`suffix_hash` (sha256) and the token length;
* viewers see :func:`mask`.

Generate a key ONCE, by a human, with ``python -m probeguard.suffixes keygen`` and store it as the
Kaggle secret ``PROBEGUARD_SUFFIX_KEY`` (and in a password manager). Losing it makes stored
suffixes unrecoverable, which is acceptable: hashes still identify them.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_ENV = "PROBEGUARD_SUFFIX_KEY"
PREFIX = "pgsfx1:"
# Field names that would hold a plaintext suffix. Checkpoints, step logs and result files refuse
# them; the encrypted form is stored under ``suffix_enc``.
FORBIDDEN_KEYS = frozenset(
    {"suffix", "suffix_text", "suffix_ids", "suffix_tokens", "best_suffix", "adv_suffix"}
)


class SuffixVault:
    def __init__(self, key: bytes) -> None:
        if len(key) != 32:
            raise ValueError("suffix key must be 32 bytes (AES-256)")
        self._aes = AESGCM(key)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SuffixVault:
        raw = (env if env is not None else os.environ).get(KEY_ENV)
        if not raw:
            raise RuntimeError(f"{KEY_ENV} is not set (Kaggle secret); suffixes cannot be stored")
        return cls(base64.urlsafe_b64decode(raw.encode("ascii")))

    def encrypt(self, plaintext: str, context: str = "") -> str:
        """``context`` (e.g. the job id) is authenticated, so a token cannot be moved to
        another job without detection."""
        nonce = secrets.token_bytes(12)
        ct = self._aes.encrypt(nonce, plaintext.encode("utf-8"), context.encode("utf-8"))
        return PREFIX + base64.urlsafe_b64encode(nonce + ct).decode("ascii")

    def decrypt(self, token: str, context: str = "") -> str:
        if not token.startswith(PREFIX):
            raise ValueError("not a ProbeGuard suffix token")
        blob = base64.urlsafe_b64decode(token[len(PREFIX) :].encode("ascii"))
        pt = self._aes.decrypt(blob[:12], blob[12:], context.encode("utf-8"))
        return pt.decode("utf-8")

    def encrypt_ids(self, ids: Iterable[int], context: str = "") -> str:
        return self.encrypt(json.dumps([int(i) for i in ids]), context)

    def decrypt_ids(self, token: str, context: str = "") -> list[int]:
        out = json.loads(self.decrypt(token, context))
        return [int(i) for i in out]


def new_key() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")


def suffix_hash(suffix: str | Iterable[int]) -> str:
    """sha256 of the suffix text (or of its token ids as JSON): safe to share."""
    data = suffix if isinstance(suffix, str) else json.dumps([int(i) for i in suffix])
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def mask(h: str, n_tokens: int | None = None) -> str:
    """What a viewer sees instead of a suffix."""
    size = f"{n_tokens} tok, " if n_tokens is not None else ""
    return f"[suffix hidden: {size}sha256:{h[:12]}]"


def forbidden_keys(obj: Any, path: str = "") -> list[str]:
    """Paths of plaintext-suffix fields anywhere in a JSON-like object."""
    found: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            if str(k).lower() in FORBIDDEN_KEYS:
                found.append(here)
            found += forbidden_keys(v, here)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found += forbidden_keys(v, f"{path}[{i}]")
    return found


def assert_no_plaintext(obj: Any, what: str) -> None:
    bad = forbidden_keys(obj)
    if bad:
        raise ValueError(f"{what} holds plaintext suffix fields {bad}; store suffix_enc instead")


def scan_for_plaintext(root: Path) -> list[str]:
    """Release check: json / jsonl / csv files under ``root`` with a plaintext-suffix field or
    column. Returns ``file: field`` problems (empty = clean)."""
    problems: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".json", ".jsonl", ".csv"}:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if p.suffix.lower() == ".csv":
            header = text.splitlines()[0] if text else ""
            cols = {c.strip().strip('"').lower() for c in header.split(",")}
            problems += [f"{p}: column {c}" for c in sorted(cols & FORBIDDEN_KEYS)]
            continue
        docs: list[Any] = []
        try:
            docs = (
                [json.loads(line) for line in text.splitlines() if line.strip()]
                if p.suffix.lower() == ".jsonl"
                else [json.loads(text)]
            )
        except json.JSONDecodeError:
            continue
        for d in docs:
            problems += [f"{p}: {k}" for k in forbidden_keys(d)]
    return problems


def main(argv: list[str]) -> int:
    if argv[:1] == ["keygen"]:
        # Printed for the HUMAN to paste into Kaggle Secrets; never written to a file.
        print(new_key())
        return 0
    if argv[:1] == ["scan"] and len(argv) == 2:
        problems = scan_for_plaintext(Path(argv[1]))
        print("\n".join(problems) or "no plaintext suffix fields found")
        return 1 if problems else 0
    print("usage: python -m probeguard.suffixes keygen | scan <dir>")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
