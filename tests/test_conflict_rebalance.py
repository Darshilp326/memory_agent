from __future__ import annotations

import pytest

from memory_agent.conflict.rebalance import RebalanceOnWrite
from memory_agent.types import (
    AddMemory,
    DeleteMemory,
    Memory,
    MemoryKind,
    ReplaceAll,
    UpdateMemory,
)


def _mem(id: str, content: str, kind: MemoryKind = MemoryKind.PREFERENCE) -> Memory:
    return Memory(id=id, user_id="u1", kind=kind, content=content)


@pytest.mark.asyncio
async def test_emits_one_replace_all_per_kind(fake_llm):
    fake_llm.enqueue_text('{"memories": ["a", "b"]}')
    fake_llm.enqueue_text('{"memories": ["x"]}')

    resolver = RebalanceOnWrite(fake_llm)
    proposed = [
        AddMemory(MemoryKind.PREFERENCE, "b"),
        AddMemory(MemoryKind.FACT, "x"),
    ]
    existing = {
        MemoryKind.PREFERENCE: [_mem("p1", "a")],
        MemoryKind.FACT: [],
    }
    out = await resolver.resolve(proposed, existing)
    assert len(out) == 2
    kinds = {e.kind for e in out if isinstance(e, ReplaceAll)}
    assert kinds == {MemoryKind.PREFERENCE, MemoryKind.FACT}


@pytest.mark.asyncio
async def test_empty_proposed_returns_nothing(fake_llm):
    resolver = RebalanceOnWrite(fake_llm)
    out = await resolver.resolve([], {})
    assert out == []
    assert fake_llm.calls == []  # no LLM call made


@pytest.mark.asyncio
async def test_falls_back_to_naive_merge_on_bad_json(fake_llm):
    fake_llm.enqueue_text("not json at all")
    resolver = RebalanceOnWrite(fake_llm)
    existing = {MemoryKind.PREFERENCE: [_mem("p1", "old")]}
    proposed = [AddMemory(MemoryKind.PREFERENCE, "new")]
    out = await resolver.resolve(proposed, existing)
    assert len(out) == 1
    assert isinstance(out[0], ReplaceAll)
    # naive merge keeps existing + adds
    assert set(out[0].contents) == {"old", "new"}


@pytest.mark.asyncio
async def test_update_routes_to_existing_kind(fake_llm):
    fake_llm.enqueue_text('{"memories": ["updated content"]}')
    resolver = RebalanceOnWrite(fake_llm)
    existing = {MemoryKind.PREFERENCE: [_mem("p1", "old content")]}
    out = await resolver.resolve([UpdateMemory(id="p1", content="updated content")], existing)
    assert len(out) == 1
    assert out[0].kind == MemoryKind.PREFERENCE


@pytest.mark.asyncio
async def test_delete_routes_to_existing_kind(fake_llm):
    fake_llm.enqueue_text('{"memories": []}')
    resolver = RebalanceOnWrite(fake_llm)
    existing = {MemoryKind.PREFERENCE: [_mem("p1", "doomed")]}
    out = await resolver.resolve([DeleteMemory(id="p1")], existing)
    assert len(out) == 1
    assert out[0].kind == MemoryKind.PREFERENCE
    assert out[0].contents == []
