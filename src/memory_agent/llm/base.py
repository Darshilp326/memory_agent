from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import Message


@runtime_checkable
class LLMClient(Protocol):
    async def chat(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> Message: ...
