"""Regex-based PII / secret prefilter.

Cheap, deterministic, no LLM. Drops obvious credential/PII patterns before
they ever reach the rebalancer or the store.
"""
from __future__ import annotations

import re

from ..types import AddMemory, MemoryEdit, ReplaceAll, UpdateMemory

# Patterns aim for high precision over recall — we only block what we're sure about.
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("anthropic_key",   re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai_key",      re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("aws_access_key",  re.compile(r"AKIA[0-9A-Z]{16}")),
    ("aws_secret",      re.compile(r"(?i)aws_secret_access_key\s*[:=]\s*[A-Za-z0-9/+=]{30,}")),
    ("github_token",    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}")),
    ("slack_token",     re.compile(r"xox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("bearer_token",    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}")),
    ("private_key",     re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----")),
    ("password_kv",     re.compile(r"(?i)\b(?:password|passwd|pwd)\s*[:=]\s*\S+")),
    ("credit_card",     re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("ssn",             re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]


def is_unsafe(text: str) -> tuple[bool, str]:
    """Return (unsafe, reason)."""
    for name, pat in PATTERNS:
        if pat.search(text):
            return True, name
    return False, ""


class RegexSafetyFilter:
    async def filter(self, edits: list[MemoryEdit]) -> list[MemoryEdit]:
        out: list[MemoryEdit] = []
        for e in edits:
            content = _content_of(e)
            if content is None:
                out.append(e)
                continue
            unsafe, _reason = is_unsafe(content)
            if not unsafe:
                out.append(e)
        return out


def _content_of(e: MemoryEdit) -> str | None:
    match e:
        case AddMemory(content=c):
            return c
        case UpdateMemory(content=c):
            return c
        case ReplaceAll(contents=cs):
            return "\n".join(cs)
        case _:
            return None
