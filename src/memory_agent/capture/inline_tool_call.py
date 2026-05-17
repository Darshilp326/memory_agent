"""Inline tool-call capture.

Tools exposed to the agent: remember, update_memory, forget. When the agent
calls one, we enqueue a *proposed* MemoryEdit — nothing is written yet. At
end_of_turn the queue is returned to the orchestrator, which runs it through
the intent detector → safety filter → conflict resolver before any write.

The "propose, don't commit" split is what gives us testable seams: the inline
plumbing is dumb; intelligence lives in the downstream gates.
"""
from __future__ import annotations

from ..types import (
    AddMemory,
    CaptureContext,
    DeleteMemory,
    MemoryEdit,
    MemoryKind,
    UpdateMemory,
)
from .base import CaptureStrategy
from .intent_detector import IntentDetector


REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "remember",
        "description": (
            "Save a new memory about the user that will be useful in future conversations. "
            "Use sparingly — only stable preferences, facts, decisions, or recipes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["preference", "fact", "decision", "recipe"],
                    "description": "Category of memory.",
                },
                "content": {
                    "type": "string",
                    "description": "A single self-contained sentence to remember.",
                },
            },
            "required": ["kind", "content"],
        },
    },
}

UPDATE_TOOL = {
    "type": "function",
    "function": {
        "name": "update_memory",
        "description": "Replace the content of an existing memory by id.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["id", "content"],
        },
    },
}

FORGET_TOOL = {
    "type": "function",
    "function": {
        "name": "forget",
        "description": "Permanently delete a memory by id.",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    },
}


class InlineToolCallCapture(CaptureStrategy):
    def __init__(self, intent_detector: IntentDetector | None = None):
        self.intent_detector = intent_detector
        self._proposed: list[MemoryEdit] = []

    def tools(self) -> list[dict]:
        return [REMEMBER_TOOL, UPDATE_TOOL, FORGET_TOOL]

    async def handle_tool_call(
        self, name: str, args: dict, ctx: CaptureContext
    ) -> str:
        if name == "remember":
            kind = MemoryKind(args["kind"])
            self._proposed.append(AddMemory(kind=kind, content=args["content"].strip()))
            return f'queued: remember {kind.value} "{args["content"]}"'
        if name == "update_memory":
            self._proposed.append(UpdateMemory(id=args["id"], content=args["content"]))
            return f'queued: update {args["id"]}'
        if name == "forget":
            self._proposed.append(DeleteMemory(id=args["id"]))
            return f'queued: forget {args["id"]}'
        return f"unknown tool: {name}"

    async def end_of_turn(self, ctx: CaptureContext) -> list[MemoryEdit]:
        edits = self._proposed
        self._proposed = []
        if not edits or self.intent_detector is None:
            return edits
        return await self.intent_detector.filter(ctx.messages, edits)
