"""Compute the added/removed delta between two snapshots of a user's memories.

ID-based because store IDs are preserved across no-change writes (see
SQLiteStore.replace_all reconciliation). Two memories with identical content
but different IDs count as one removal + one addition — which is the truth.
"""
from __future__ import annotations

from .types import Memory


def diff_memories(
    before: list[Memory], after: list[Memory]
) -> tuple[list[Memory], list[Memory]]:
    b = {m.id: m for m in before}
    a = {m.id: m for m in after}
    added = [a[i] for i in a.keys() - b.keys()]
    removed = [b[i] for i in b.keys() - a.keys()]
    return added, removed
