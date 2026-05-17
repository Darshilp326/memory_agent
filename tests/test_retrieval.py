from __future__ import annotations

import pytest

from memory_agent.retrieval.profile_plus_semantic import ProfilePlusSemanticRetrieval
from memory_agent.types import Memory, MemoryKind, RetrievalContext


def _put(store, content, kind=MemoryKind.PREFERENCE):
    import asyncio

    from memory_agent.embeddings.fake import FakeEmbedder
    emb = asyncio.get_event_loop().run_until_complete(FakeEmbedder(32).embed(content))
    store.put(Memory(id=content, user_id="u1", kind=kind, content=content, embedding=emb))


@pytest.mark.asyncio
async def test_retrieve_returns_topk_semantic(store, fake_llm, fake_embedder):
    # Populate
    import asyncio
    for content, kind in [
        ("prefers Python", MemoryKind.PREFERENCE),
        ("prefers tabs",   MemoryKind.PREFERENCE),
        ("works at XYZ", MemoryKind.FACT),
        ("likes coffee",   MemoryKind.FACT),
    ]:
        emb = await fake_embedder.embed(content)
        store.put(Memory(id=content, user_id="u1", kind=kind, content=content, embedding=emb))

    fake_llm.enqueue_text("Senior engineer who prefers Python.")  # profile

    r = ProfilePlusSemanticRetrieval(store, fake_embedder, fake_llm, top_k=2, refresh_every=5)
    result = await r.retrieve(RetrievalContext(
        user_id="u1", session_id="s1",
        user_message="what language should I use?",
        recent_messages=[],
    ))
    assert result.profile == "Senior engineer who prefers Python."
    assert len(result.memories) == 2


@pytest.mark.asyncio
async def test_profile_cached_until_refresh(store, fake_llm, fake_embedder):
    emb = await fake_embedder.embed("uses python")
    store.put(Memory(id="m1", user_id="u1", kind=MemoryKind.PREFERENCE, content="uses python", embedding=emb))

    fake_llm.enqueue_text("PROFILE_V1")
    r = ProfilePlusSemanticRetrieval(store, fake_embedder, fake_llm, top_k=2, refresh_every=2)

    ctx = RetrievalContext(user_id="u1", session_id="s1", user_message="hi", recent_messages=[])

    # call 1: regen → V1 (cached state: turns=0)
    assert (await r.retrieve(ctx)).profile == "PROFILE_V1"
    # calls 2,3: cache returns V1, bumping turns to 1,2
    assert (await r.retrieve(ctx)).profile == "PROFILE_V1"
    assert (await r.retrieve(ctx)).profile == "PROFILE_V1"

    # call 4: turns=2 is no longer < refresh_every → regen
    fake_llm.enqueue_text("PROFILE_V2")
    assert (await r.retrieve(ctx)).profile == "PROFILE_V2"


@pytest.mark.asyncio
async def test_profile_none_when_no_memories(store, fake_llm, fake_embedder):
    r = ProfilePlusSemanticRetrieval(store, fake_embedder, fake_llm)
    result = await r.retrieve(RetrievalContext(
        user_id="u1", session_id="s1", user_message="hi", recent_messages=[]
    ))
    assert result.profile is None
    assert result.memories == []
    assert fake_llm.calls == []  # no LLM call when nothing to summarize


@pytest.mark.asyncio
async def test_mark_used_bumps_timestamp(store, fake_llm, fake_embedder):
    emb = await fake_embedder.embed("python")
    store.put(Memory(id="m1", user_id="u1", kind=MemoryKind.PREFERENCE, content="python", embedding=emb))

    fake_llm.enqueue_text("PROFILE")
    r = ProfilePlusSemanticRetrieval(store, fake_embedder, fake_llm, top_k=5)
    await r.retrieve(RetrievalContext(
        user_id="u1", session_id="s1", user_message="python?", recent_messages=[]
    ))
    assert store.get("m1").last_used_at is not None
