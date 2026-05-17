from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import RetrievalContext, RetrievalResult


@runtime_checkable
class RetrievalStrategy(Protocol):
    async def retrieve(self, ctx: RetrievalContext) -> RetrievalResult: ...
