"""Agent orchestrator.

One file, one method (`chat`), composes the eight strategies for a single
conversational turn. The orchestration is fixed; what each strategy *does*
is swappable via [config.py](src/memory_agent/config.py).

Turn shape:
  1. Retrieval — pull profile + top-k memories for the user's message.
  2. Build system prompt (base + profile + retrieved memories).
  3. Session window — trim/summarize older turns.
  4. LLM call (with capture tools) → run tool-call loop to fixed point.
  5. End-of-turn pipeline: capture → safety → conflict → store.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from uuid import uuid4

from ._noop_filter import drop_noops
from .capture.base import CaptureStrategy
from .conflict.base import ConflictResolver
from .embeddings.base import Embedder
from .llm.base import LLMClient
from .prompts import load as load_prompt
from .retrieval.base import RetrievalStrategy
from .safety.base import SafetyFilter
from .session.base import SessionContextManager
from .store.base import MemoryStore
from .types import (
    AddMemory,
    CaptureContext,
    DeleteMemory,
    Memory,
    MemoryEdit,
    MemoryKind,
    Message,
    ReplaceAll,
    RetrievalContext,
    RetrievalResult,
    UpdateMemory,
)

log = logging.getLogger("memory_agent")


@dataclass
class Agent:
    llm: LLMClient
    store: MemoryStore
    embedder: Embedder
    capture: CaptureStrategy
    retrieval: RetrievalStrategy
    conflict: ConflictResolver
    session: SessionContextManager
    safety: SafetyFilter
    user_id: str
    session_id: str
    messages: list[Message] = field(default_factory=list)
    _base_system: str = field(default_factory=lambda: load_prompt("system"))

    async def chat(self, user_text: str) -> str:
        self.messages.append(Message(role="user", content=user_text))
        if hasattr(self.store, "log_message"):
            self.store.log_message(self.session_id, "user", user_text)

        # 1. Retrieve
        ret = await self.retrieval.retrieve(RetrievalContext(
            user_id=self.user_id,
            session_id=self.session_id,
            user_message=user_text,
            recent_messages=self.messages,
        ))
        system = self._build_system(ret)

        # 2. Session window
        windowed, rolling = await self.session.prepare(self.messages)
        if rolling:
            windowed = [Message(role="system", content=f"[Earlier in this session]\n{rolling}")] + windowed

        # 3. LLM + tool-call loop
        tools = self.capture.tools()
        response = await self.llm.chat(windowed, system=system, tools=tools)

        loop_guard = 0
        while response.tool_calls and loop_guard < 5:
            loop_guard += 1
            tool_results: list[Message] = []
            for tc in response.tool_calls:
                try:
                    result = await self.capture.handle_tool_call(
                        tc.name, tc.arguments, self._capture_ctx()
                    )
                except Exception as exc:
                    result = f"error: {exc}"
                tool_results.append(Message(
                    role="tool", content=result, tool_call_id=tc.id
                ))
            self.messages.append(response)
            self.messages.extend(tool_results)
            windowed_inner = windowed + [response] + tool_results
            response = await self.llm.chat(windowed_inner, system=system, tools=tools)

        self.messages.append(response)
        if hasattr(self.store, "log_message") and response.content:
            self.store.log_message(self.session_id, "assistant", response.content)

        # 4. End-of-turn pipeline
        await self._run_capture_pipeline(self.capture.end_of_turn)

        return response.content

    async def end_session(self) -> None:
        """Run end-of-session capture (a no-op for the inline strategy)."""
        await self._run_capture_pipeline(self.capture.end_of_session)

    async def _run_capture_pipeline(self, hook) -> None:
        proposed = await hook(self._capture_ctx())
        if not proposed:
            return
        existing = self.store.list(self.user_id)
        proposed = drop_noops(proposed, existing)
        if not proposed:
            return
        proposed = await self.safety.filter(proposed)
        if not proposed:
            return
        final = await self.conflict.resolve(proposed, _group_by_kind(existing))
        await self._apply(final)

    async def _apply(self, edits: list[MemoryEdit]) -> None:
        for e in edits:
            match e:
                case AddMemory(kind=k, content=c):
                    emb = await self.embedder.embed(c)
                    self.store.put(Memory(
                        id=uuid4().hex,
                        user_id=self.user_id,
                        kind=k,
                        content=c,
                        embedding=emb,
                    ))
                case UpdateMemory(id=i, content=c):
                    emb = await self.embedder.embed(c)
                    self.store.update(i, content=c, embedding=emb)
                case DeleteMemory(id=i):
                    self.store.delete(i)
                case ReplaceAll(kind=k, contents=cs):
                    await self.store.replace_all(self.user_id, k, cs, self.embedder)

    def _capture_ctx(self) -> CaptureContext:
        return CaptureContext(
            user_id=self.user_id,
            session_id=self.session_id,
            messages=self.messages,
            store=self.store,
        )

    def _build_system(self, ret: RetrievalResult) -> str:
        parts: list[str] = [self._base_system]
        if ret.profile:
            parts.append(f"<user_profile>\n{ret.profile}\n</user_profile>")
        if ret.memories:
            parts.append("<retrieved_memories>")
            for m in ret.memories:
                parts.append(f"- ({m.kind.value}, id={m.id}) {m.content}")
            parts.append("</retrieved_memories>")
        return "\n\n".join(parts)


def _group_by_kind(memories: list[Memory]) -> dict[MemoryKind, list[Memory]]:
    out: dict[MemoryKind, list[Memory]] = defaultdict(list)
    for m in memories:
        out[m.kind].append(m)
    return out
