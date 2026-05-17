from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..embeddings.base import Embedder
from ..types import Memory, MemoryKind


@runtime_checkable
class MemoryStore(Protocol):
    def put(self, m: Memory) -> Memory: ...
    def get(self, id: str) -> Memory | None: ...
    def update(self, id: str, **fields) -> Memory: ...
    def delete(self, id: str) -> None: ...
    def list(
        self,
        user_id: str,
        kind: MemoryKind | None = None,
    ) -> list[Memory]: ...
    def search(
        self,
        user_id: str,
        query_embedding: list[float],
        k: int = 10,
        kind: MemoryKind | None = None,
    ) -> list[tuple[Memory, float]]: ...
    async def replace_all(
        self,
        user_id: str,
        kind: MemoryKind,
        new_contents: list[str],
        embedder: Embedder,
    ) -> None: ...
    def mark_used(self, id: str) -> None: ...
