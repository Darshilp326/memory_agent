"""Profile blob + semantic top-k retrieval.

Two ingredients are injected into each turn's system prompt:

1. A short LLM-maintained "profile" summarizing who the user is. It's
   rewritten every PROFILE_REFRESH_EVERY turns from preferences + facts so
   the agent doesn't need to read every memory each turn.

2. Top-k semantically similar memories (across all kinds) for the current
   user message. `last_used_at` is bumped on each hit so retention policies
   can use it.
"""
from __future__ import annotations

import json
import re

from ..embeddings.base import Embedder
from ..llm.base import LLMClient
from ..prompts import load as load_prompt
from ..store.sqlite import SQLiteStore
from ..types import Memory, MemoryKind, Message, RetrievalContext, RetrievalResult

PROFILE_REFRESH_EVERY = 5  # turns
TOP_K = 5


class ProfilePlusSemanticRetrieval:
    def __init__(
        self,
        store: SQLiteStore,
        embedder: Embedder,
        llm: LLMClient,
        top_k: int = TOP_K,
        refresh_every: int = PROFILE_REFRESH_EVERY,
    ):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k
        self.refresh_every = refresh_every
        self._profile_prompt = load_prompt("profile")

    async def retrieve(self, ctx: RetrievalContext) -> RetrievalResult:
        profile = await self._get_or_refresh_profile(ctx.user_id)
        memories = await self._semantic_topk(ctx.user_id, ctx.user_message)
        for m in memories:
            self.store.mark_used(m.id)
        return RetrievalResult(profile=profile, memories=memories)

    async def _get_or_refresh_profile(self, user_id: str) -> str | None:
        blob, turns = self.store.get_profile(user_id)
        if blob and turns < self.refresh_every:
            self.store.set_profile(user_id, blob, turns + 1)
            return blob
        return await self._regenerate_profile(user_id)

    async def _regenerate_profile(self, user_id: str) -> str | None:
        prefs = self.store.list(user_id, kind=MemoryKind.PREFERENCE)
        facts = self.store.list(user_id, kind=MemoryKind.FACT)
        if not prefs and not facts:
            self.store.set_profile(user_id, "", 0)
            return None
        body = "PREFERENCES:\n" + ("\n".join(f"- {m.content}" for m in prefs) or "(none)") \
            + "\n\nFACTS:\n" + ("\n".join(f"- {m.content}" for m in facts) or "(none)")
        resp = await self.llm.chat(
            messages=[Message(role="user", content=body)],
            system=self._profile_prompt,
            max_tokens=300,
        )
        blob = resp.content.strip()
        self.store.set_profile(user_id, blob, 0)
        return blob or None

    async def _semantic_topk(self, user_id: str, query: str) -> list[Memory]:
        q_emb = await self.embedder.embed(query)
        hits = self.store.search(user_id, q_emb, k=self.top_k)
        return [m for m, _ in hits]
