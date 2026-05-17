"""Rebalance-on-write conflict resolution.

For each MemoryKind touched by a batch of proposed edits, we:
  1. Apply the proposals naively to get the new candidate set of contents.
  2. Ask an LLM to merge, dedupe, and resolve contradictions across the
     candidate set (kind by kind).
  3. Emit one ReplaceAll(kind, contents) — the agent applies it transactionally.

This collapses dedup, supersession, and contradiction handling into the
write path, which means a single read-modify-write per turn handles every
"stretch goal" around conflicts and types.

"""
from __future__ import annotations

import json
from collections import defaultdict

from .._llm_json import parse_json_object
from ..llm.base import LLMClient
from ..prompts import load as load_prompt
from ..types import (
    AddMemory,
    DeleteMemory,
    Memory,
    MemoryEdit,
    MemoryKind,
    Message,
    ReplaceAll,
    UpdateMemory,
)


class RebalanceOnWrite:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self._template = load_prompt("rebalance")

    async def resolve(
        self,
        proposed: list[MemoryEdit],
        existing_by_kind: dict[MemoryKind, list[Memory]],
    ) -> list[MemoryEdit]:
        if not proposed:
            return []

        # 1. Group edits by the kind they touch. UpdateMemory and DeleteMemory
        #    reference an id — look up its current kind.
        touched: dict[MemoryKind, list[MemoryEdit]] = defaultdict(list)
        id_to_kind: dict[str, MemoryKind] = {
            m.id: k for k, ms in existing_by_kind.items() for m in ms
        }
        for e in proposed:
            match e:
                case AddMemory(kind=k):
                    touched[k].append(e)
                case UpdateMemory(id=i) | DeleteMemory(id=i):
                    k = id_to_kind.get(i)
                    if k is not None:
                        touched[k].append(e)
                case ReplaceAll(kind=k):  # already pre-resolved, pass through
                    touched[k].append(e)

        # 2. For each touched kind, ask the LLM to rebalance.
        out: list[MemoryEdit] = []
        for kind, edits in touched.items():
            existing = existing_by_kind.get(kind, [])
            new_contents = await self._rebalance_kind(kind, existing, edits)
            out.append(ReplaceAll(kind=kind, contents=new_contents))
        return out

    async def _rebalance_kind(
        self,
        kind: MemoryKind,
        existing: list[Memory],
        edits: list[MemoryEdit],
    ) -> list[str]:
        existing_lines = [f"- (id={m.id}) {m.content}" for m in existing]
        proposed_lines: list[str] = []
        for e in edits:
            match e:
                case AddMemory(content=c):
                    proposed_lines.append(f"- ADD: {c}")
                case UpdateMemory(id=i, content=c):
                    proposed_lines.append(f"- UPDATE id={i}: {c}")
                case DeleteMemory(id=i):
                    proposed_lines.append(f"- DELETE id={i}")
                case ReplaceAll(contents=cs):
                    for c in cs:
                        proposed_lines.append(f"- KEEP: {c}")

        body = (
            f"=== CURRENT {kind.value.upper()} MEMORIES ===\n"
            + ("\n".join(existing_lines) or "(none)")
            + "\n\n=== PROPOSED EDITS ===\n"
            + "\n".join(proposed_lines)
        )
        system = self._template.replace("{kind}", kind.value)
        resp = await self.llm.chat(
            messages=[Message(role="user", content=body)],
            system=system,
            max_tokens=800,
        )
        try:
            data = parse_json_object(resp.content)
        except (ValueError, json.JSONDecodeError):
            # If the rebalancer fails, fall back to naive merge: keep existing
            # contents + adds, drop deleted ids, apply updates.
            return _naive_merge(existing, edits)
        return [str(x).strip() for x in data.get("memories", []) if str(x).strip()]


def _naive_merge(existing: list[Memory], edits: list[MemoryEdit]) -> list[str]:
    by_id: dict[str, str] = {m.id: m.content for m in existing}
    extras: list[str] = []
    for e in edits:
        match e:
            case AddMemory(content=c):
                extras.append(c)
            case UpdateMemory(id=i, content=c):
                if i in by_id:
                    by_id[i] = c
            case DeleteMemory(id=i):
                by_id.pop(i, None)
            case ReplaceAll(contents=cs):
                extras.extend(cs)
    return list(by_id.values()) + extras
