"""Drop edits that wouldn't change store state.

Generic over capture strategy: any pipeline whose model can re-affirm a memory
it already has, or hallucinate an id for update/delete, benefits from this.
"""
from __future__ import annotations

from .types import AddMemory, DeleteMemory, Memory, MemoryEdit, UpdateMemory


def drop_noops(edits: list[MemoryEdit], existing: list[Memory]) -> list[MemoryEdit]:
    by_id = {m.id: m for m in existing}
    existing_keys = {(m.kind, m.content.strip()) for m in existing}

    out: list[MemoryEdit] = []
    for e in edits:
        match e:
            case UpdateMemory(id=i, content=c):
                cur = by_id.get(i)
                if cur is not None and cur.content.strip() == c.strip():
                    continue
            case AddMemory(kind=k, content=c):
                if (k, c.strip()) in existing_keys:
                    continue
            case DeleteMemory(id=i):
                if i not in by_id:
                    continue
        out.append(e)
    return out
