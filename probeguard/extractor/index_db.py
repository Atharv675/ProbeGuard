"""PostgreSQL index of activation shards (BRIEF 8.2 ``activation_shards``).

The shard sidecars on disk are the source of truth; ``sync`` (re)loads them into the table so
the API/dashboard can list what is cached. Idempotent: rows are keyed by ``path``. Tested on
SQLite; the real target is the compose Postgres (``PROBEGUARD_DATABASE_URL``).
Columns beyond the brief (kind, shard_id, revision, format_id, hidden, seconds, n_tokens) are
additive. Schema is created with ``create_all`` until Alembic migrations arrive with the API.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    Column,
    DateTime,
    Engine,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    select,
)

from probeguard.extractor import shards

metadata = MetaData()

activation_shards = Table(
    "activation_shards",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("model", String(200), nullable=False),
    Column("layers", Text, nullable=False),  # JSON list, TaskTracker layer index
    Column("path", Text, nullable=False, unique=True),
    Column("n_examples", Integer, nullable=False),
    Column("checksum", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("kind", String(16), nullable=False),
    Column("shard_id", Integer, nullable=False),
    Column("revision", String(64), nullable=False),
    Column("format_id", String(64), nullable=False),
    Column("hidden", Integer, nullable=False),
    Column("seconds", Float, nullable=False),
    Column("n_tokens", Integer, nullable=False),
)


def engine_for(url: str) -> Engine:
    return create_engine(url, future=True)


def sync(engine: Engine, roots: Sequence[Path]) -> int:
    """Replace the rows of every shard found under ``roots``; returns the number indexed."""
    metadata.create_all(engine)
    rows = []
    for kind in ("task", "example"):
        for side in shards.iter_sidecars(roots, kind):
            m = shards.read_meta(side)
            created = datetime.fromisoformat(m.created_at) if m.created_at else datetime.now(UTC)
            rows.append(
                {
                    "model": m.model_id,
                    "layers": json.dumps(m.layers),
                    "path": str(side.with_suffix(".npz").resolve()),
                    "n_examples": m.n,
                    "checksum": m.sha256,
                    "created_at": created,
                    "kind": m.kind,
                    "shard_id": m.shard_id,
                    "revision": m.revision,
                    "format_id": m.format_id,
                    "hidden": m.hidden,
                    "seconds": m.seconds,
                    "n_tokens": m.n_tokens,
                }
            )
    with engine.begin() as conn:
        paths = [r["path"] for r in rows]
        for i in range(0, len(paths), 500):
            conn.execute(
                delete(activation_shards).where(activation_shards.c.path.in_(paths[i : i + 500]))
            )
        if rows:
            conn.execute(insert(activation_shards), rows)
    return len(rows)


def count(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        res = conn.execute(
            select(activation_shards.c.kind, func.sum(activation_shards.c.n_examples)).group_by(
                activation_shards.c.kind
            )
        )
        return {str(k): int(v) for k, v in res}
