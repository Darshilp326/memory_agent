"""Shared data types used by every module.

These are the only types that cross module boundaries; everything else is an
implementation detail of a single strategy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MemoryKind(str, Enum):
    PREFERENCE = "preference"
    FACT = "fact"
    DECISION = "decision"
    RECIPE = "recipe"


@dataclass
class Memory:
    id: str
    user_id: str
    kind: MemoryKind
    content: str
    embedding: list[float] | None = None
    created_at: datetime = field(default_factory=_utcnow)
    last_used_at: datetime | None = None


@dataclass(frozen=True)
class AddMemory:
    kind: MemoryKind
    content: str


@dataclass(frozen=True)
class UpdateMemory:
    id: str
    content: str


@dataclass(frozen=True)
class DeleteMemory:
    id: str


@dataclass(frozen=True)
class ReplaceAll:
    """Replace every memory of `kind` for a user with `contents`.

    Emitted by RebalanceOnWrite — one ReplaceAll per touched kind collapses
    add/update/delete/dedup into a single transactional operation.
    """
    kind: MemoryKind
    contents: list[str]


MemoryEdit = AddMemory | UpdateMemory | DeleteMemory | ReplaceAll


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None


@dataclass
class CaptureContext:
    user_id: str
    session_id: str
    messages: list[Message]
    store: Any  # MemoryStore — avoiding circular import


@dataclass
class RetrievalContext:
    user_id: str
    session_id: str
    user_message: str
    recent_messages: list[Message]


@dataclass
class RetrievalResult:
    profile: str | None
    memories: list[Memory]
