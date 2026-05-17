from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import Memory, MemoryEdit, MemoryKind


@runtime_checkable
class ConflictResolver(Protocol):
    async def resolve(
        self,
        proposed: list[MemoryEdit],
        existing_by_kind: dict[MemoryKind, list[Memory]],
    ) -> list[MemoryEdit]:
        """Take proposed edits + current store state, return the edits to actually apply."""
        ...
