"""Sliding window with rolling summary.

Keeps the last `window_size` messages verbatim. Whenever the conversation
exceeds the window, the oldest messages are folded into a rolling summary
returned alongside the window (so the agent prepends it as a system note).

The summary is regenerated lazily when overflow happens, not every turn.
"""
from __future__ import annotations

from ..llm.base import LLMClient
from ..prompts import load as load_prompt
from ..types import Message


class SlidingWindowWithRollingSummary:
    def __init__(self, llm: LLMClient, window_size: int = 20):
        self.llm = llm
        self.window_size = window_size
        self._summary: str | None = None
        self._summarized_through: int = 0  # index up to which we've summarized
        self._template = load_prompt("rolling_summary")

    async def prepare(self, messages: list[Message]) -> tuple[list[Message], str | None]:
        if len(messages) <= self.window_size:
            return messages, self._summary

        overflow_end = len(messages) - self.window_size
        if overflow_end > self._summarized_through:
            to_summarize = messages[self._summarized_through:overflow_end]
            self._summary = await self._summarize(to_summarize, self._summary)
            self._summarized_through = overflow_end

        windowed = messages[-self.window_size:]
        return windowed, self._summary

    async def _summarize(
        self, messages: list[Message], prior: str | None
    ) -> str:
        body_lines: list[str] = []
        if prior:
            body_lines.append(f"PRIOR SUMMARY:\n{prior}\n")
        body_lines.append("NEW TURNS:")
        for m in messages:
            body_lines.append(f"{m.role.upper()}: {m.content}")
        resp = await self.llm.chat(
            messages=[Message(role="user", content="\n".join(body_lines))],
            system=self._template,
            max_tokens=400,
        )
        return resp.content.strip()
