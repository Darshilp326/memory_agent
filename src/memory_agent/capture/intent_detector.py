"""LLM-based gate before any memory write.

Why this exists: the main agent's tool calls are noisy. It will sometimes try
to remember things the user didn't actually express (paraphrases that change
meaning, transient state, questions misread as facts). The intent detector
runs as a second pass — it sees only the recent turn and the proposed edit
and votes APPROVE/REJECT with a confidence score. Below threshold = drop.

"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Sequence

from .._llm_json import parse_json_object
from ..llm.base import LLMClient
from ..prompts import load as load_prompt
from ..types import AddMemory, DeleteMemory, Message, MemoryEdit, UpdateMemory


@dataclass
class IntentDecision:
    approve: bool
    confidence: float
    reason: str


def _describe_edit(edit: MemoryEdit) -> str:
    match edit:
        case AddMemory(kind=k, content=c):
            return f'ADD {k.value}: "{c}"'
        case UpdateMemory(id=i, content=c):
            return f'UPDATE id={i}: "{c}"'
        case DeleteMemory(id=i):
            return f'DELETE id={i}'
        case _:
            return repr(edit)


def _recent_turn_text(messages: Sequence[Message]) -> str:
    # Last user message + last assistant message
    last_user = next((m for m in reversed(messages) if m.role == "user"), None)
    last_asst = next((m for m in reversed(messages) if m.role == "assistant"), None)
    out: list[str] = []
    if last_user:
        out.append(f"USER: {last_user.content}")
    if last_asst:
        out.append(f"ASSISTANT: {last_asst.content}")
    return "\n".join(out)


class IntentDetector:
    """Gates proposed memory writes via a small LLM call."""

    def __init__(self, llm: LLMClient, threshold: float = 0.8):
        self.llm = llm
        self.threshold = threshold
        self._system = load_prompt("intent_detection")

    async def classify(
        self, messages: Sequence[Message], edit: MemoryEdit
    ) -> IntentDecision:
        prompt = (
            f"=== RECENT TURN ===\n{_recent_turn_text(messages)}\n\n"
            f"=== PROPOSED EDIT ===\n{_describe_edit(edit)}"
        )
        resp = await self.llm.chat(
            messages=[Message(role="user", content=prompt)],
            system=self._system,
            max_tokens=200,
        )
        try:
            data = parse_json_object(resp.content)
        except (ValueError, json.JSONDecodeError):
            # Fail closed: don't store anything we can't validate.
            return IntentDecision(False, 0.0, "intent detector parse error")
        action = data.get("action", "REJECT").upper()
        conf = float(data.get("confidence", 0.0))
        reason = data.get("reason", "")
        approve = action == "APPROVE" and conf >= self.threshold
        return IntentDecision(approve, conf, reason)

    async def filter(
        self, messages: Sequence[Message], edits: list[MemoryEdit]
    ) -> list[MemoryEdit]:
        """Drop edits the detector rejects. One LLM call per edit, run in parallel."""
        decisions = await asyncio.gather(
            *(self.classify(messages, e) for e in edits)
        )
        return [e for e, d in zip(edits, decisions) if d.approve]
