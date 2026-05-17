"""End-to-end persistence: two Agent instances against the same SQLite file.

Memory established in agent #1 must be retrievable by agent #2 in a fresh
process simulation. The LLM is mocked so this test is deterministic and
network-free.
"""
from __future__ import annotations

import pytest

from memory_agent.agent import Agent
from memory_agent.capture.inline_tool_call import InlineToolCallCapture
from memory_agent.capture.intent_detector import IntentDetector
from memory_agent.conflict.rebalance import RebalanceOnWrite
from memory_agent.embeddings.fake import FakeEmbedder
from memory_agent.llm.fake import FakeLLM
from memory_agent.retrieval.profile_plus_semantic import ProfilePlusSemanticRetrieval
from memory_agent.safety.regex import RegexSafetyFilter
from memory_agent.session.sliding_summary import SlidingWindowWithRollingSummary
from memory_agent.store.sqlite import SQLiteStore
from memory_agent.types import MemoryKind, Message, ToolCall


def _make_agent(db_path: str, session_id: str, llm: FakeLLM) -> Agent:
    embedder = FakeEmbedder(32)
    store = SQLiteStore(db_path)
    store.upsert_session(session_id, "u1", None)
    return Agent(
        llm=llm,
        store=store,
        embedder=embedder,
        capture=InlineToolCallCapture(intent_detector=IntentDetector(llm, threshold=0.8)),
        retrieval=ProfilePlusSemanticRetrieval(store, embedder, llm, top_k=3, refresh_every=2),
        conflict=RebalanceOnWrite(llm),
        session=SlidingWindowWithRollingSummary(llm, window_size=20),
        safety=RegexSafetyFilter(),
        user_id="u1",
        session_id=session_id,
    )


@pytest.mark.asyncio
async def test_memory_persists_across_agent_instances(db_path):
    # ----- SESSION 1 -----
    llm1 = FakeLLM()
    # No existing memories → profile call returns nothing (skipped — empty store)
    # Turn 1 response: assistant calls `remember(preference, "prefers Python")`
    llm1.enqueue(Message(
        role="assistant", content="",
        tool_calls=[ToolCall(id="t1", name="remember",
                             arguments={"kind": "preference", "content": "prefers Python over Go"})],
    ))
    # Final assistant reply after tool result
    llm1.enqueue_text("Got it — I'll remember you prefer Python.")
    # Intent detector approves
    llm1.enqueue_text('{"action": "APPROVE", "confidence": 0.95, "reason": ""}')
    # Rebalancer returns merged set
    llm1.enqueue_text('{"memories": ["prefers Python over Go"]}')

    agent1 = _make_agent(db_path, "s1", llm1)
    reply = await agent1.chat("I prefer Python over Go.")
    assert "Python" in reply
    agent1.store.close()  # type: ignore[attr-defined]

    # Verify the memory landed on disk
    store_check = SQLiteStore(db_path)
    prefs = store_check.list("u1", kind=MemoryKind.PREFERENCE)
    assert any("Python" in m.content for m in prefs)
    store_check.close()

    # ----- SESSION 2 (fresh agent, same DB) -----
    llm2 = FakeLLM()
    # Profile regeneration call (first retrieval, no profile yet)
    llm2.enqueue_text("User is a developer who prefers Python over Go.")
    # Main LLM reply — referencing the retrieved memory
    llm2.enqueue_text("Based on your preference, let's use Python.")

    agent2 = _make_agent(db_path, "s2", llm2)
    reply2 = await agent2.chat("What language should we use for this new tool?")

    # The agent must have received the prior memory in its system prompt
    main_call = llm2.calls[1]  # 0 is profile gen, 1 is the main chat
    system_prompt = main_call["system"]
    assert "prefers Python over Go" in system_prompt
    assert "Python" in reply2


@pytest.mark.asyncio
async def test_rebalance_replaces_not_appends(db_path):
    llm = FakeLLM()
    # Turn 1: remember "tabs"
    llm.enqueue(Message(
        role="assistant", content="",
        tool_calls=[ToolCall(id="t1", name="remember",
                             arguments={"kind": "preference", "content": "uses tabs"})],
    ))
    llm.enqueue_text("ok")
    llm.enqueue_text('{"action": "APPROVE", "confidence": 0.95}')
    llm.enqueue_text('{"memories": ["uses tabs"]}')

    agent = _make_agent(db_path, "s1", llm)
    await agent.chat("I use tabs")

    # Turn 2: correction — "spaces"
    # Profile regen fires first now that turn 1 left a memory behind.
    llm.enqueue_text("User prefers tabs.")
    llm.enqueue(Message(
        role="assistant", content="",
        tool_calls=[ToolCall(id="t2", name="remember",
                             arguments={"kind": "preference", "content": "uses spaces"})],
    ))
    llm.enqueue_text("ok corrected")
    llm.enqueue_text('{"action": "APPROVE", "confidence": 0.95}')
    # Rebalancer resolves the contradiction — returns ONLY the new one
    llm.enqueue_text('{"memories": ["uses spaces"]}')

    await agent.chat("actually I use spaces, not tabs")

    prefs = agent.store.list("u1", kind=MemoryKind.PREFERENCE)  # type: ignore[attr-defined]
    assert {m.content for m in prefs} == {"uses spaces"}
