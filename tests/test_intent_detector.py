from __future__ import annotations

import pytest

from memory_agent.capture.intent_detector import IntentDetector
from memory_agent.types import AddMemory, Message, MemoryKind


@pytest.mark.asyncio
async def test_approve_when_confidence_above_threshold(fake_llm):
    fake_llm.enqueue_text('{"action": "APPROVE", "confidence": 0.95, "reason": "user said so"}')
    det = IntentDetector(fake_llm, threshold=0.8)
    msgs = [Message("user", "I love Python"), Message("assistant", "Noted.")]
    decision = await det.classify(msgs, AddMemory(MemoryKind.PREFERENCE, "prefers Python"))
    assert decision.approve
    assert decision.confidence == pytest.approx(0.95)


@pytest.mark.asyncio
async def test_reject_when_below_threshold(fake_llm):
    fake_llm.enqueue_text('{"action": "APPROVE", "confidence": 0.5, "reason": "unsure"}')
    det = IntentDetector(fake_llm, threshold=0.8)
    decision = await det.classify([], AddMemory(MemoryKind.PREFERENCE, "x"))
    assert not decision.approve


@pytest.mark.asyncio
async def test_reject_action_overrides(fake_llm):
    fake_llm.enqueue_text('{"action": "REJECT", "confidence": 0.99, "reason": "transient"}')
    det = IntentDetector(fake_llm, threshold=0.8)
    decision = await det.classify([], AddMemory(MemoryKind.PREFERENCE, "x"))
    assert not decision.approve


@pytest.mark.asyncio
async def test_invalid_json_fails_closed(fake_llm):
    fake_llm.enqueue_text("nope not json")
    det = IntentDetector(fake_llm)
    decision = await det.classify([], AddMemory(MemoryKind.PREFERENCE, "x"))
    assert not decision.approve
    assert "parse error" in decision.reason


@pytest.mark.asyncio
async def test_filter_drops_rejected(fake_llm):
    fake_llm.enqueue_text('{"action": "APPROVE", "confidence": 0.9, "reason": ""}')
    fake_llm.enqueue_text('{"action": "REJECT", "confidence": 0.95, "reason": ""}')
    det = IntentDetector(fake_llm, threshold=0.8)
    edits = [
        AddMemory(MemoryKind.PREFERENCE, "keep"),
        AddMemory(MemoryKind.PREFERENCE, "drop"),
    ]
    kept = await det.filter([Message("user", "x")], edits)
    assert len(kept) == 1
    assert kept[0].content == "keep"
