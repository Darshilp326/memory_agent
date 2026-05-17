from __future__ import annotations

import pytest

from memory_agent.capture.inline_tool_call import InlineToolCallCapture
from memory_agent.types import AddMemory, CaptureContext, DeleteMemory, MemoryKind, UpdateMemory


def _ctx(store):
    return CaptureContext(user_id="u1", session_id="s1", messages=[], store=store)


@pytest.mark.asyncio
async def test_remember_enqueues_add(store):
    cap = InlineToolCallCapture(intent_detector=None)
    await cap.handle_tool_call("remember", {"kind": "preference", "content": "tabs"}, _ctx(store))
    edits = await cap.end_of_turn(_ctx(store))
    assert len(edits) == 1
    assert isinstance(edits[0], AddMemory)
    assert edits[0].kind == MemoryKind.PREFERENCE
    assert edits[0].content == "tabs"


@pytest.mark.asyncio
async def test_update_and_forget_enqueue(store):
    cap = InlineToolCallCapture(intent_detector=None)
    await cap.handle_tool_call("update_memory", {"id": "abc", "content": "spaces"}, _ctx(store))
    await cap.handle_tool_call("forget", {"id": "def"}, _ctx(store))
    edits = await cap.end_of_turn(_ctx(store))
    assert len(edits) == 2
    assert isinstance(edits[0], UpdateMemory) and edits[0].id == "abc"
    assert isinstance(edits[1], DeleteMemory) and edits[1].id == "def"


@pytest.mark.asyncio
async def test_end_of_turn_clears_queue(store):
    cap = InlineToolCallCapture(intent_detector=None)
    await cap.handle_tool_call("remember", {"kind": "fact", "content": "a"}, _ctx(store))
    first = await cap.end_of_turn(_ctx(store))
    second = await cap.end_of_turn(_ctx(store))
    assert len(first) == 1
    assert second == []


def test_tools_schema_exposes_three_tools():
    cap = InlineToolCallCapture()
    names = {t["function"]["name"] for t in cap.tools()}
    assert names == {"remember", "update_memory", "forget"}
