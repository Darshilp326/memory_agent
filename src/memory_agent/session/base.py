from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import Message


@runtime_checkable
class SessionContextManager(Protocol):
    async def prepare(
        self, messages: list[Message]
    ) -> tuple[list[Message], str | None]:
        """Returns (windowed_messages, rolling_summary_or_None)."""
        ...
