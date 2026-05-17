from __future__ import annotations

from memory_agent._noop_filter import drop_noops
from memory_agent.types import (
    AddMemory,
    DeleteMemory,
    Memory,
    MemoryKind,
    UpdateMemory,
)


def _mem(id: str, content: str, kind: MemoryKind = MemoryKind.PREFERENCE) -> Memory:
    return Memory(id=id, user_id="u1", kind=kind, content=content)


def test_drops_update_with_identical_content():
    existing = [_mem("m1", "uses tabs")]
    assert drop_noops([UpdateMemory(id="m1", content="uses tabs")], existing) == []


def test_keeps_update_with_real_change():
    existing = [_mem("m1", "uses tabs")]
    kept = drop_noops([UpdateMemory(id="m1", content="uses spaces")], existing)
    assert len(kept) == 1


def test_drops_add_that_duplicates_existing_content():
    existing = [_mem("m1", "uses tabs")]
    assert drop_noops([AddMemory(MemoryKind.PREFERENCE, "uses tabs")], existing) == []


def test_keeps_add_with_new_content():
    existing = [_mem("m1", "uses tabs")]
    kept = drop_noops([AddMemory(MemoryKind.PREFERENCE, "uses spaces")], existing)
    assert len(kept) == 1


def test_drops_delete_for_nonexistent_id():
    existing = [_mem("m1", "uses tabs")]
    assert drop_noops([DeleteMemory(id="hallucinated")], existing) == []


def test_keeps_delete_for_existing_id():
    existing = [_mem("m1", "uses tabs")]
    kept = drop_noops([DeleteMemory(id="m1")], existing)
    assert len(kept) == 1


def test_treats_whitespace_as_equivalent():
    existing = [_mem("m1", "uses tabs")]
    assert drop_noops([UpdateMemory(id="m1", content="  uses tabs  ")], existing) == []
