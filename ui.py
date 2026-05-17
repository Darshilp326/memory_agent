"""Streamlit UI for the memory agent.

Launch:
    make ui        # or: streamlit run ui.py

What it shows:
- Chat thread with the assistant's replies.
- Each assistant turn has an expandable "tool calls" block listing the
  remember/update/forget invocations the LLM made.
- Live "memory diff" block under each turn — what was added/removed by the
  end-of-turn pipeline.
- Sidebar with the full memory store, grouped by kind, with per-item
  delete buttons and a "wipe all" / "new session" control.
"""
from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from memory_agent._diff import diff_memories
from memory_agent.config import build_agent_b
from memory_agent.types import MemoryKind


st.set_page_config(page_title="Memory Agent", layout="wide", page_icon="🧠")


# ---------- session state ----------

def _new_session_id() -> str:
    return uuid4().hex[:12]


def _init_state() -> None:
    if "user_id" not in st.session_state:
        st.session_state.user_id = os.environ.get("MEMORY_AGENT_USER", "default")
    if "db_path" not in st.session_state:
        st.session_state.db_path = os.environ.get("MEMORY_AGENT_DB", "./memory.db")
    if "session_id" not in st.session_state:
        st.session_state.session_id = _new_session_id()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "agent" not in st.session_state:
        st.session_state.agent = build_agent_b(
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id,
            db_path=st.session_state.db_path,
        )


def _reset_session() -> None:
    st.session_state.session_id = _new_session_id()
    st.session_state.history = []
    st.session_state.agent = build_agent_b(
        user_id=st.session_state.user_id,
        session_id=st.session_state.session_id,
        db_path=st.session_state.db_path,
    )


# ---------- chat turn ----------

async def _run_turn(prompt: str):
    agent = st.session_state.agent
    store = agent.store
    user_id = agent.user_id

    mem_before = store.list(user_id)
    msg_idx_before = len(agent.messages)

    reply = await agent.chat(prompt)

    tool_calls = [
        {"name": tc.name, "args": tc.arguments}
        for m in agent.messages[msg_idx_before:]
        for tc in m.tool_calls
    ]
    added, removed = diff_memories(mem_before, store.list(user_id))
    return reply, tool_calls, added, removed


# ---------- render ----------

_init_state()

with st.sidebar:
    st.title("🧠 Memory Agent")

    col1, col2 = st.columns(2)
    if col1.button("🔄 New session", use_container_width=True):
        _reset_session()
        st.rerun()
    if col2.button("🗑️ Wipe memory", use_container_width=True):
        store = st.session_state.agent.store
        for m in store.list(st.session_state.user_id):
            store.delete(m.id)
        st.session_state.history = []
        st.rerun()

    st.divider()

    # Memory inspector
    store = st.session_state.agent.store
    rows = store.list(st.session_state.user_id)
    st.subheader(f"Memories ({len(rows)})")
    by_kind: dict[MemoryKind, list] = {}
    for m in rows:
        by_kind.setdefault(m.kind, []).append(m)
    for kind in MemoryKind:
        kind_rows = by_kind.get(kind, [])
        st.markdown(f"**{kind.value}** ({len(kind_rows)})")
        if not kind_rows:
            st.caption("_(none yet)_")
            continue
        for m in kind_rows:
            c1, c2 = st.columns([6, 1])
            c1.markdown(f"<small><code>{m.id[:6]}</code> {m.content}</small>",
                        unsafe_allow_html=True)
            if c2.button("✕", key=f"del_{m.id}", help="forget"):
                store.delete(m.id)
                st.rerun()

# Main pane: chat thread
st.title("Chat")
st.caption(
    f"user=`{st.session_state.user_id}` · db=`{st.session_state.db_path}` · "
    f"model=`{os.environ.get('LITELLM_MODEL', 'default')}`"
)

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["content"] or "_(no text reply — only tool calls)_")
        if turn.get("tool_calls"):
            with st.expander(f"🔧 {len(turn['tool_calls'])} tool call(s)"):
                for tc in turn["tool_calls"]:
                    st.code(f"{tc['name']}({tc['args']})", language="python")
        if turn.get("added") or turn.get("removed"):
            with st.expander("📝 memory diff"):
                for m in turn.get("added", []):
                    st.markdown(f"<span style='color:#2ea043'>+ remembered</span> "
                                f"<code>{m.kind.value}</code> {m.content}",
                                unsafe_allow_html=True)
                for m in turn.get("removed", []):
                    st.markdown(f"<span style='color:#cf222e'>− forgot</span> "
                                f"<code>{m.kind.value}</code> {m.content}",
                                unsafe_allow_html=True)

prompt = st.chat_input("Type a message…")
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.spinner("thinking…"):
        reply, tool_calls, added, removed = asyncio.run(_run_turn(prompt))
    st.session_state.history.append({
        "role": "assistant",
        "content": reply,
        "tool_calls": tool_calls,
        "added": added,
        "removed": removed,
    })
    st.rerun()
