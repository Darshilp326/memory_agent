"""Wiring — the only file you edit to switch approaches.

SQLite store +
inline-tool-call capture with intent detection + rebalance-on-write +
profile+semantic retrieval + sliding-window-with-rolling-summary +
regex+LLM-judge safety.

Add `build_agent_a` / `build_agent_c` here when you want to ship those
approaches — every concrete strategy module under the same Protocol.
"""
from __future__ import annotations

import os

from .agent import Agent
from .capture.inline_tool_call import InlineToolCallCapture
from .capture.intent_detector import IntentDetector
from .conflict.rebalance import RebalanceOnWrite
from .embeddings.base import Embedder
from .embeddings.local import LocalEmbedder
from .llm.base import LLMClient
from .llm.litellm_client import LiteLLMClient
from .retrieval.profile_plus_semantic import ProfilePlusSemanticRetrieval
from .safety.llm_judge import CompositeSafetyFilter, LLMJudgeSafetyFilter
from .safety.regex import RegexSafetyFilter
from .session.sliding_summary import SlidingWindowWithRollingSummary
from .store.sqlite import SQLiteStore


def build_agent_b(
    *,
    user_id: str,
    session_id: str,
    db_path: str | None = None,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    intent_threshold: float = 0.8,
    window_size: int = 20,
    enable_llm_safety: bool = True,
) -> Agent:
    db_path = db_path or os.environ.get("MEMORY_AGENT_DB", "./memory.db")
    llm = llm or LiteLLMClient()
    embedder = embedder or LocalEmbedder()
    store = SQLiteStore(db_path)
    store.upsert_session(session_id, user_id, summary=None)

    capture = InlineToolCallCapture(intent_detector=IntentDetector(llm, intent_threshold))
    conflict = RebalanceOnWrite(llm)
    retrieval = ProfilePlusSemanticRetrieval(store, embedder, llm)
    session_mgr = SlidingWindowWithRollingSummary(llm, window_size=window_size)
    safety = CompositeSafetyFilter(
        RegexSafetyFilter(),
        *( (LLMJudgeSafetyFilter(llm),) if enable_llm_safety else () ),
    )

    return Agent(
        llm=llm,
        store=store,
        embedder=embedder,
        capture=capture,
        retrieval=retrieval,
        conflict=conflict,
        session=session_mgr,
        safety=safety,
        user_id=user_id,
        session_id=session_id,
    )
