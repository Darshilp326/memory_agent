from __future__ import annotations

import pytest

from memory_agent.session.sliding_summary import SlidingWindowWithRollingSummary
from memory_agent.types import Message


def _msgs(n: int) -> list[Message]:
    out = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        out.append(Message(role=role, content=f"msg{i}"))
    return out


@pytest.mark.asyncio
async def test_no_summary_below_window(fake_llm):
    s = SlidingWindowWithRollingSummary(fake_llm, window_size=10)
    windowed, summary = await s.prepare(_msgs(5))
    assert summary is None
    assert windowed == _msgs(5)
    assert fake_llm.calls == []


@pytest.mark.asyncio
async def test_summary_triggered_on_overflow(fake_llm):
    fake_llm.enqueue_text("[summary of first 5]")
    s = SlidingWindowWithRollingSummary(fake_llm, window_size=10)
    messages = _msgs(15)
    windowed, summary = await s.prepare(messages)
    assert summary == "[summary of first 5]"
    assert len(windowed) == 10
    assert windowed[0].content == "msg5"


@pytest.mark.asyncio
async def test_summary_extends_on_further_overflow(fake_llm):
    fake_llm.enqueue_text("[summary v1]").enqueue_text("[summary v2]")
    s = SlidingWindowWithRollingSummary(fake_llm, window_size=5)
    await s.prepare(_msgs(8))  # summarizes msgs 0..2
    _, summary = await s.prepare(_msgs(10))  # extends to msgs 0..4
    assert summary == "[summary v2]"
    assert len(fake_llm.calls) == 2
