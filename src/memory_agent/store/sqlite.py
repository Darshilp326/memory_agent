"""SQLite-backed memory store with numpy-blob embeddings.

Cosine similarity is computed in numpy over an in-process scan of the user's
embeddings. Fine up to ~10k memories per user; swap for sqlite-vec at scale.
"""
from __future__ import annotations

import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from ..embeddings.base import Embedder
from ..types import Memory, MemoryKind

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding BLOB,
    created_at TEXT NOT NULL,
    last_used_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_mem_user_kind ON memories(user_id, kind);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    summary TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_msg_session ON messages(session_id);

CREATE TABLE IF NOT EXISTS profile (
    user_id TEXT PRIMARY KEY,
    blob TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    turns_since_refresh INTEGER NOT NULL DEFAULT 0
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _enc(vec: list[float] | None) -> bytes | None:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def _dec(blob: bytes | None) -> list[float] | None:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32).tolist()


def _parse_dt(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _row_to_memory(r: sqlite3.Row) -> Memory:
    return Memory(
        id=r["id"],
        user_id=r["user_id"],
        kind=MemoryKind(r["kind"]),
        content=r["content"],
        embedding=_dec(r["embedding"]),
        created_at=_parse_dt(r["created_at"]),
        last_used_at=_parse_dt(r["last_used_at"]),
    )


class SQLiteStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False is required for Streamlit (each rerun is a
        # new thread) and safe here because access is serialized through the
        # Agent — never concurrent.
        self._conn = sqlite3.connect(
            self.db_path, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)

    # ---- Memory CRUD ----

    def put(self, m: Memory) -> Memory:
        self._conn.execute(
            """INSERT INTO memories
               (id, user_id, kind, content, embedding, created_at, last_used_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (m.id, m.user_id, m.kind.value, m.content, _enc(m.embedding),
             m.created_at.isoformat() if m.created_at else _now(),
             m.last_used_at.isoformat() if m.last_used_at else None),
        )
        return m

    def get(self, id: str) -> Memory | None:
        r = self._conn.execute("SELECT * FROM memories WHERE id = ?", (id,)).fetchone()
        return _row_to_memory(r) if r else None

    def update(self, id: str, **fields) -> Memory:
        existing = self.get(id)
        if not existing:
            raise KeyError(id)
        if "embedding" in fields:
            fields["embedding"] = _enc(fields["embedding"])
        if "kind" in fields and isinstance(fields["kind"], MemoryKind):
            fields["kind"] = fields["kind"].value
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._conn.execute(f"UPDATE memories SET {cols} WHERE id = ?",
                           (*fields.values(), id))
        return self.get(id)  # type: ignore[return-value]

    def delete(self, id: str) -> None:
        self._conn.execute("DELETE FROM memories WHERE id = ?", (id,))

    def list(
        self,
        user_id: str,
        kind: MemoryKind | None = None,
    ) -> list[Memory]:
        sql = "SELECT * FROM memories WHERE user_id = ?"
        params: list = [user_id]
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind.value)
        sql += " ORDER BY created_at ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_memory(r) for r in rows]

    def search(
        self,
        user_id: str,
        query_embedding: list[float],
        k: int = 10,
        kind: MemoryKind | None = None,
    ) -> list[tuple[Memory, float]]:
        rows = self.list(user_id, kind=kind)
        rows = [m for m in rows if m.embedding is not None]
        if not rows:
            return []
        mat = np.asarray([m.embedding for m in rows], dtype=np.float32)
        q = np.asarray(query_embedding, dtype=np.float32)
        # cosine: vectors stored normalized by the embedder, but renormalize defensively
        mat_n = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
        q_n = q / (np.linalg.norm(q) + 1e-12)
        scores = mat_n @ q_n
        idx = np.argsort(-scores)[:k]
        return [(rows[int(i)], float(scores[int(i)])) for i in idx]

    async def replace_all(
        self,
        user_id: str,
        kind: MemoryKind,
        new_contents: list[str],
        embedder: Embedder,
    ) -> None:
        """Reconcile (user_id, kind) memories with `new_contents`.

        Entries whose content matches an existing memory verbatim keep their
        id, embedding, and last_used_at — only genuinely new content gets a
        fresh row, only genuinely removed content gets deleted. This makes
        per-turn diffs reflect actual semantic change instead of churn.
        """
        from uuid import uuid4

        existing = self.list(user_id, kind=kind)
        existing_by_content: dict[str, str] = {m.content: m.id for m in existing}

        keep_ids: set[str] = set()
        to_insert: list[str] = []
        for content in new_contents:
            if content in existing_by_content and existing_by_content[content] not in keep_ids:
                keep_ids.add(existing_by_content[content])
            else:
                to_insert.append(content)

        delete_ids = [m.id for m in existing if m.id not in keep_ids]
        new_embeddings = await embedder.embed_batch(to_insert) if to_insert else []
        now = _now()

        try:
            self._conn.execute("BEGIN")
            if delete_ids:
                placeholders = ",".join("?" * len(delete_ids))
                self._conn.execute(
                    f"DELETE FROM memories WHERE id IN ({placeholders})", delete_ids
                )
            for content, emb in zip(to_insert, new_embeddings):
                self._conn.execute(
                    """INSERT INTO memories
                       (id, user_id, kind, content, embedding, created_at, last_used_at)
                       VALUES (?, ?, ?, ?, ?, ?, NULL)""",
                    (uuid4().hex, user_id, kind.value, content, _enc(emb), now),
                )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def mark_used(self, id: str) -> None:
        self._conn.execute(
            "UPDATE memories SET last_used_at = ? WHERE id = ?", (_now(), id)
        )

    # ---- Profile ----

    def get_profile(self, user_id: str) -> tuple[str | None, int]:
        r = self._conn.execute(
            "SELECT blob, turns_since_refresh FROM profile WHERE user_id = ?", (user_id,)
        ).fetchone()
        return (r["blob"], r["turns_since_refresh"]) if r else (None, 0)

    def set_profile(self, user_id: str, blob: str, turns_since_refresh: int = 0) -> None:
        self._conn.execute(
            """INSERT INTO profile (user_id, blob, updated_at, turns_since_refresh)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET
                 blob = excluded.blob,
                 updated_at = excluded.updated_at,
                 turns_since_refresh = excluded.turns_since_refresh""",
            (user_id, blob, _now(), turns_since_refresh),
        )

    def bump_profile_turns(self, user_id: str) -> int:
        existing = self.get_profile(user_id)
        new_turns = existing[1] + 1
        self.set_profile(user_id, existing[0] or "", new_turns)
        return new_turns

    # ---- Session/message logging (used by CLI + rolling summary) ----

    def upsert_session(self, session_id: str, user_id: str, summary: str | None) -> None:
        self._conn.execute(
            """INSERT INTO sessions (id, user_id, started_at, summary)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET summary = excluded.summary""",
            (session_id, user_id, _now(), summary),
        )

    def get_session_summary(self, session_id: str) -> str | None:
        r = self._conn.execute(
            "SELECT summary FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return r["summary"] if r else None

    def log_message(self, session_id: str, role: str, content: str) -> None:
        self._conn.execute(
            """INSERT INTO messages (session_id, role, content, created_at)
               VALUES (?, ?, ?, ?)""",
            (session_id, role, content, _now()),
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):  # for tests
        return self

    def __exit__(self, *args):
        self.close()
