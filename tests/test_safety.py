from __future__ import annotations

import pytest

from memory_agent.safety.regex import RegexSafetyFilter, is_unsafe
from memory_agent.types import AddMemory, MemoryKind, UpdateMemory


@pytest.mark.parametrize(
    "text",
    [
        "my key is sk-ant-api03-thisisaverylongtokenstring1234567890ABC",
        "OpenAI key: sk-AbCdEfGhIjKlMnOpQrStUvWxYz1234567890",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789",
        "password: hunter2hunter2!",
        "-----BEGIN RSA PRIVATE KEY-----",
        "card 4111 1111 1111 1111",
        "SSN 123-45-6789",
    ],
)
def test_regex_blocks_known_patterns(text):
    unsafe, reason = is_unsafe(text)
    assert unsafe, f"should have blocked: {text} ({reason})"


@pytest.mark.parametrize(
    "text",
    [
        "I prefer tabs over spaces.",
        "I work at XYZ.",
        "Use Python for new tools.",
        "My name is Darshil.",
    ],
)
def test_regex_allows_normal_text(text):
    unsafe, _ = is_unsafe(text)
    assert not unsafe


@pytest.mark.asyncio
async def test_filter_drops_unsafe_edits():
    f = RegexSafetyFilter()
    edits = [
        AddMemory(kind=MemoryKind.PREFERENCE, content="prefers tabs"),
        AddMemory(kind=MemoryKind.FACT, content="my key is sk-ant-api-aaaaaaaaaaaaaaaaaaaaaa"),
        UpdateMemory(id="x", content="password: secret123secret123"),
    ]
    kept = await f.filter(edits)
    assert len(kept) == 1
    assert kept[0].content == "prefers tabs"
