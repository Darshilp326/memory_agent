"""LLM-judge safety check.

A second pass after the regex filter for cases the regex can't catch
(e.g. natural-language disclosures like "my password is hunter2"). Composable
with RegexSafetyFilter via CompositeSafetyFilter.
"""
from __future__ import annotations

import asyncio
import json

from .._llm_json import parse_json_object
from ..llm.base import LLMClient
from ..prompts import load as load_prompt
from ..safety.regex import _content_of
from ..types import MemoryEdit, Message


class LLMJudgeSafetyFilter:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self._system = load_prompt("safety_judge")

    async def filter(self, edits: list[MemoryEdit]) -> list[MemoryEdit]:
        contents = [_content_of(e) for e in edits]
        # Edits with no string content (e.g. plain DeleteMemory) pass through
        # for free; everything else gets an LLM check in parallel.
        verdicts = await asyncio.gather(*(
            self._is_safe(c) for c in contents if c is not None
        ))
        verdict_iter = iter(verdicts)
        return [
            e for e, c in zip(edits, contents)
            if c is None or next(verdict_iter)
        ]

    async def _is_safe(self, content: str) -> bool:
        resp = await self.llm.chat(
            messages=[Message(role="user", content=content)],
            system=self._system,
            max_tokens=100,
        )
        try:
            data = parse_json_object(resp.content)
        except (ValueError, json.JSONDecodeError):
            return False  # fail closed
        return bool(data.get("safe", False))


class CompositeSafetyFilter:
    """Runs filters in sequence; an edit must survive each one."""

    def __init__(self, *filters):
        self.filters = filters

    async def filter(self, edits: list[MemoryEdit]) -> list[MemoryEdit]:
        for f in self.filters:
            edits = await f.filter(edits)
        return edits
