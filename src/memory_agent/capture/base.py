from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import CaptureContext, MemoryEdit


@runtime_checkable
class CaptureStrategy(Protocol):
    """Decides what (if anything) to remember from a conversation turn.

    Different strategies fire at different points:
      - inline tool-call capture: hooks tools() / handle_tool_call()
      - end-of-turn extractor:    overrides end_of_turn()
      - end-of-session:           overrides end_of_session()
    """

    def tools(self) -> list[dict]:
        """JSON-Schema tool definitions the agent should expose to the LLM."""
        return []

    async def handle_tool_call(
        self, name: str, args: dict, ctx: CaptureContext
    ) -> str:
        """Handle one of the tools returned by tools(). Returns a string result."""
        raise NotImplementedError

    async def end_of_turn(self, ctx: CaptureContext) -> list[MemoryEdit]:
        """Called once per assistant turn after tool calls resolve."""
        return []

    async def end_of_session(self, ctx: CaptureContext) -> list[MemoryEdit]:
        return []
