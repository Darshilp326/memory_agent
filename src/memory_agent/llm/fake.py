"""Deterministic scripted LLM for tests.

Tests script responses by registering them via `enqueue(...)`. Responses are
returned in order. Each test gets a fresh FakeLLM via the conftest fixture.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable

from ..types import Message, ToolCall


class FakeLLM:
    def __init__(self, responses: Iterable[Message] = ()):
        self._queue: deque[Message] = deque(responses)
        self.calls: list[dict] = []

    def enqueue(self, *messages: Message) -> "FakeLLM":
        for m in messages:
            self._queue.append(m)
        return self

    def enqueue_text(self, text: str) -> "FakeLLM":
        return self.enqueue(Message(role="assistant", content=text))

    def enqueue_tool_call(self, name: str, arguments: dict, call_id: str = "tc_1") -> "FakeLLM":
        return self.enqueue(Message(
            role="assistant", content="",
            tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
        ))

    async def chat(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> Message:
        self.calls.append({"messages": messages, "system": system, "tools": tools})
        if not self._queue:
            return Message(role="assistant", content="(fake LLM: no scripted response)")
        return self._queue.popleft()
