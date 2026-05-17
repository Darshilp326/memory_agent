from __future__ import annotations

import pytest

from memory_agent.store.sqlite import SQLiteStore
from memory_agent.types import Memory, MemoryKind


def _mk(content: str, emb: list[float], kind: MemoryKind = MemoryKind.PREFERENCE) -> Memory:
    return Memory(
        id=content,  # use content as id for test legibility
        user_id="u1",
        kind=kind,
        content=content,
        embedding=emb,
    )


def test_put_and_get(store):
    m = _mk("prefers tabs", [1.0, 0.0])
    store.put(m)
    got = store.get("prefers tabs")
    assert got is not None
    assert got.content == "prefers tabs"
    assert got.kind == MemoryKind.PREFERENCE
    assert got.embedding == pytest.approx([1.0, 0.0])


def test_list_filters_by_kind(store):
    store.put(_mk("a", [1.0, 0.0], MemoryKind.PREFERENCE))
    store.put(_mk("b", [0.0, 1.0], MemoryKind.FACT))
    store.put(_mk("c", [0.5, 0.5], MemoryKind.PREFERENCE))

    prefs = store.list("u1", kind=MemoryKind.PREFERENCE)
    assert {m.content for m in prefs} == {"a", "c"}


def test_update(store):
    store.put(_mk("hello", [1.0, 0.0]))
    store.update("hello", content="hi", embedding=[0.0, 1.0])
    got = store.get("hello")
    assert got.content == "hi"
    assert got.embedding == pytest.approx([0.0, 1.0])


def test_delete(store):
    store.put(_mk("x", [1.0, 0.0]))
    store.delete("x")
    assert store.get("x") is None


def test_search_returns_top_k_by_cosine(store):
    store.put(_mk("python", [1.0, 0.0, 0.0]))
    store.put(_mk("ruby",   [0.9, 0.1, 0.0]))
    store.put(_mk("c++",    [0.0, 1.0, 0.0]))

    hits = store.search("u1", [1.0, 0.0, 0.0], k=2)
    assert [m.content for m, _ in hits] == ["python", "ruby"]
    assert hits[0][1] > hits[1][1]


@pytest.mark.asyncio
async def test_replace_all_is_transactional(store, fake_embedder):
    store.put(_mk("old1", [1.0, 0.0], MemoryKind.PREFERENCE))
    store.put(_mk("old2", [0.0, 1.0], MemoryKind.PREFERENCE))
    store.put(_mk("kept", [0.5, 0.5], MemoryKind.FACT))

    await store.replace_all("u1", MemoryKind.PREFERENCE, ["new1", "new2", "new3"], fake_embedder)

    prefs = store.list("u1", kind=MemoryKind.PREFERENCE)
    assert {m.content for m in prefs} == {"new1", "new2", "new3"}
    for m in prefs:
        assert m.embedding is not None
        assert len(m.embedding) == fake_embedder.dim

    # other kinds untouched
    facts = store.list("u1", kind=MemoryKind.FACT)
    assert [m.content for m in facts] == ["kept"]


def test_persistence_across_instances(db_path):
    s1 = SQLiteStore(db_path)
    s1.put(_mk("persists", [1.0, 0.0]))
    s1.close()

    s2 = SQLiteStore(db_path)
    got = s2.get("persists")
    assert got is not None
    assert got.content == "persists"
    s2.close()


def test_mark_used_sets_timestamp(store):
    store.put(_mk("touched", [1.0, 0.0]))
    assert store.get("touched").last_used_at is None
    store.mark_used("touched")
    assert store.get("touched").last_used_at is not None


def test_profile_roundtrip(store):
    assert store.get_profile("u1") == (None, 0)
    store.set_profile("u1", "blob v1", 0)
    assert store.get_profile("u1") == ("blob v1", 0)
    store.bump_profile_turns("u1")
    assert store.get_profile("u1") == ("blob v1", 1)
