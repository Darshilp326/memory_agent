from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import MemoryEdit


@runtime_checkable
class SafetyFilter(Protocol):
    async def filter(self, edits: list[MemoryEdit]) -> list[MemoryEdit]:
        """Drop or sanitize edits that would store sensitive content."""
        ...
