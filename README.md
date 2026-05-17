# Memory Agent

A conversational agent with persistent, cross-session memory. Each module sits
behind a Protocol so swapping the storage substrate, capture strategy, or
conflict-resolution policy is a change in [config.py](src/memory_agent/config.py),
not a rewrite.


## Quickstart

```sh
make setup        # one-shot: venv + install deps + create .env from template
# edit .env: pick a model + set the matching provider key, e.g.
#   LITELLM_MODEL=gemini/gemini-2.5-flash
#   GEMINI_API_KEY=...
make test         # tests, fully offline (FakeLLM + FakeEmbedder)
make ui           # Streamlit web UI — chat + live memory inspector + tool-call cards
```

The LLM provider is fronted by **LiteLLM** — pick any model from its catalog
(Gemini, Claude, GPT, Mistral, ...) by setting `LITELLM_MODEL` + the matching
provider env var. Switching providers is a one-line change in `.env`.

Other useful targets:

| Command | What it does |
|---|---|
| `make setup` | One-shot: create `.venv`, install everything, scaffold `.env`. |
| `make test` / `make test-fast` | Run the test suite (mocked LLM, no network). |
| `make ui` | Launch the Streamlit UI: chat + expandable tool calls + per-turn memory diff + sidebar memory inspector with delete buttons. |
| `make inspect` | Dump every memory in the local DB grouped by kind. |
| `make wipe` | Delete `memory.db`. |
| `make clean` | Remove venv, caches, all `*.db` files. |

Inside the UI:

- Type at the bottom of the page to chat.
- Each assistant turn shows an expandable **🔧 tool calls** card and a **📝 memory diff** card.
- Sidebar groups memories by kind (`preference`, `fact`, `decision`, `recipe`) with a `✕` button per entry to forget it.
- **New session** clears the chat thread; memory persists. **Wipe memory** clears the store.

---

## Architecture

```
                       ┌────────────────────────────────────────────┐
                       │                 Agent                      │
                       │  (orchestrates one turn end-to-end)        │
                       └─────────────┬──────────────────────────────┘
                                     │
       ┌──────────────┬──────────────┼──────────────┬──────────────┬──────────────┐
       ▼              ▼              ▼              ▼              ▼              ▼
  MemoryStore   CaptureStrategy  RetrievalStrat   ConflictResolver SessionCtxMgr  SafetyFilter
   (SQLite)    (InlineToolCall  (Profile+         (Rebalance-      (Sliding +     (Regex +
                + IntentDetect)  Semantic)         OnWrite)         RollingSum)    LLMJudge)
                                     │
                                     ▼
                                 LLMClient
                              (LiteLLM / Fake)
```

Every box is one Protocol. The `Agent` class never references a concrete
implementation; it only talks to the Protocols. To swap an approach you
register a different concrete class in [config.py](src/memory_agent/config.py).

### What's stored where

Everything persistent lives in one SQLite file (`memory.db` by default), in four tables:

| Table | Row shape | What it holds | Written by | Read by |
|---|---|---|---|---|
| `memories` | `id, user_id, kind, content, embedding (float32 BLOB), created_at, last_used_at` | The typed atomic memories. One row per memory. Embedding is `np.float32.tobytes()`. | `SQLiteStore.put` / `update` / `delete` / `replace_all` | `SQLiteStore.list` / `get` / `search` (cosine in numpy) |
| `profile` | `user_id, blob, updated_at, turns_since_refresh` | Per-user LLM-summarized profile string + a counter so we regenerate every 5 turns. | `SQLiteStore.set_profile` / `bump_profile_turns` | `SQLiteStore.get_profile` |
| `sessions` | `id, user_id, started_at, summary` | One row per conversation session. `summary` is the rolling within-session summary used when the message window overflows. | `SQLiteStore.upsert_session` | `SQLiteStore.get_session_summary` |
| `messages` | `id, session_id, role, content, created_at` | Append-only conversation log (every user + assistant turn). Used by the rolling-summary builder. | `SQLiteStore.log_message` | `SessionContextManager` |

Schema: [store/sqlite.py:19-55](src/memory_agent/store/sqlite.py#L19-L55). In addition there is **in-process state** that does not persist across processes:

- `Agent.messages` — the current session's running message list.
- `InlineToolCallCapture._proposed` — edits the LLM queued via tool calls this turn, drained at end-of-turn.

### One turn, end to end

Trace of a single `Agent.chat(user_text)` call ([agent.py:62](src/memory_agent/agent.py#L62)). Suppose the user types: *"I prefer Python over Go."*

**1. Log the inbound message.** [`agent.py:63-65`](src/memory_agent/agent.py#L63-L65)
→ append `Message(role="user", ...)` to `Agent.messages` (in-memory) and `INSERT` into `messages` table (durable conversation log).

**2. Retrieve context.** [`ProfilePlusSemanticRetrieval.retrieve`](src/memory_agent/retrieval/profile_plus_semantic.py#L44-L49) does two things:
  - **Profile blob.** `SELECT blob, turns_since_refresh FROM profile WHERE user_id = ?`. If `turns_since_refresh < 5`, increment and return the cached blob. Otherwise read all `preference` + `fact` rows from `memories`, hand them to the LLM with [`prompts/profile.md`](src/memory_agent/prompts/profile.md), and `UPSERT` the new blob with counter reset to 0.
  - **Top-k semantic.** Embed the user message via [`embedder.embed`](src/memory_agent/embeddings/local.py) (MiniLM, local). Then [`SQLiteStore.search`](src/memory_agent/store/sqlite.py#L153-L171): load all of this user's embeddings into a numpy matrix, cosine-similarity against the query, return the top 5 `Memory` objects. For each hit, `UPDATE memories SET last_used_at = NOW()` so retention policies can see what's actually being used.

**3. Build the system prompt.** [`Agent._build_system`](src/memory_agent/agent.py#L156-L165) concatenates the base prompt + `<user_profile>...</user_profile>` block + `<retrieved_memories>` block listing each hit as `(kind, id) content`. The `id` is included so the LLM can target it with `update_memory` / `forget`.

**4. Prepare the message window.** [`SessionContextManager.prepare`](src/memory_agent/session/sliding_summary.py) keeps the last 20 messages verbatim. If older messages just fell out, it asks the LLM (with [`prompts/rolling_summary.md`](src/memory_agent/prompts/rolling_summary.md)) to extend the rolling summary stored in `sessions.summary` and prepends it as a synthetic `system` message: `"[Earlier in this session]\n..."`.

**5. LLM turn with capture tools.** [`agent.py:82-103`](src/memory_agent/agent.py#L82-L103). The LLM receives the system prompt, the windowed messages, and three tool definitions: `remember`, `update_memory`, `forget` ([capture/inline_tool_call.py:25-78](src/memory_agent/capture/inline_tool_call.py#L25-L78)). For our example, the LLM calls `remember(kind="preference", content="prefers Python over Go")`. The handler **does not write to SQLite**. It just appends an `AddMemory(...)` to `InlineToolCallCapture._proposed` (in-memory queue) and returns `"queued: remember preference \"prefers Python over Go\""` as the tool result. The loop runs until the LLM produces a final text response (loop-guarded at 5 iterations).

**6. End-of-turn write pipeline.** [`Agent._run_capture_pipeline`](src/memory_agent/agent.py#L117-L126) drains the queued edits and runs four gates in order:

  a. **`_drop_noops`** ([capture/inline_tool_call.py:116-142](src/memory_agent/capture/inline_tool_call.py#L116-L142)) — reads `SELECT * FROM memories WHERE user_id = ?` and discards any `AddMemory` whose `(kind, content)` already exists or any `UpdateMemory` that wouldn't change content. Pure-Python, no LLM call.

  b. **Intent detector** ([capture/intent_detector.py](src/memory_agent/capture/intent_detector.py)) — one LLM call with [`prompts/intent_detection.md`](src/memory_agent/prompts/intent_detection.md) asking "did the user actually intend to commit this?" Keeps only edits scoring ≥ 0.8. Cheap insurance against the model hallucinating memories.

  c. **Safety filter** ([safety/](src/memory_agent/safety/)) — regex pass (API keys, credit cards, SSN, PEM headers) then an LLM judge for natural-language leaks. Drops unsafe edits silently.

  d. **Conflict resolver** ([conflict/rebalance.py](src/memory_agent/conflict/rebalance.py)) — groups surviving edits by `kind`. For each touched kind, reads existing rows of that kind from `memories`, hands `(existing, proposed)` to an LLM with [`prompts/rebalance.md`](src/memory_agent/prompts/rebalance.md), and emits a single `ReplaceAll(kind, contents)` containing the merged set.

**7. Commit to SQLite.** [`Agent._apply`](src/memory_agent/agent.py#L128-L146) dispatches to [`SQLiteStore.replace_all`](src/memory_agent/store/sqlite.py#L173-L221), which is the one place real writes happen:

  - Pull existing rows of that kind, key by `content`.
  - For each new content string, if it matches an existing row verbatim → keep the existing `id`, `embedding`, `last_used_at`. Otherwise queue for `INSERT`.
  - Rows that didn't survive the diff → queue for `DELETE`.
  - Inside a single `BEGIN` / `COMMIT`: batch-embed only the genuinely-new contents (`embedder.embed_batch`), `INSERT` them with fresh `uuid4` ids, `DELETE` the removed ids.

So the LLM paraphrasing unchanged memories during rebalance is a no-op — the diff sees identical content and keeps the row.

**8. Return.** Final assistant text is logged to `messages` (durable) and appended to `Agent.messages` (in-memory), then returned to the caller. Profile counter is bumped on the *next* retrieve call.

### How retrieval surfaces a memory in a future session

When a new process starts up tomorrow and the user says *"write me a quick reverse-list function"*:

1. A fresh `Agent` is built with the same `SQLiteStore(db_path)` → all four tables are intact on disk; `Agent.messages` starts empty.
2. **Profile blob** path: `SELECT blob FROM profile WHERE user_id = ?` returns the LLM-summarized "uses Python, prefers tabs, ..." text. It goes into the system prompt every turn — so even before semantic search runs, the LLM already knows the user.
3. **Semantic top-k** path: the new message is embedded; cosine-scored against every stored embedding for this user; "prefers Python over Go" comes back with high similarity and is injected as `<retrieved_memories>` with its `id`. The LLM uses it to pick the language, without the user having to re-state it. `last_used_at` is bumped on the hit.
4. No new edits this turn → end-of-turn pipeline sees an empty queue and is a no-op. No LLM calls beyond the main chat call.

### File layout

```
src/memory_agent/
├── types.py                    Memory, MemoryEdit, Message, Contexts
├── agent.py                    Agent orchestrator
├── config.py                   THE swap point: build_agent_b()
├── cli.py                      REPL + /memory commands
├── llm/                        LLMClient Protocol + LiteLLM + Fake
├── embeddings/                 Embedder Protocol + Local (MiniLM) + Fake
├── store/                      MemoryStore Protocol + SQLite impl
├── capture/                    CaptureStrategy + InlineToolCall + IntentDetector
├── retrieval/                  RetrievalStrategy + ProfilePlusSemantic
├── conflict/                   ConflictResolver + RebalanceOnWrite
├── session/                    SessionContextManager + SlidingWindowWithRollingSummary
├── safety/                     SafetyFilter + Regex + LLMJudge + Composite
└── prompts/                    .md prompt templates (system, intent_detection, rebalance, safety_judge, profile, rolling_summary)
```

---

## Design decisions and reasoning

### 1. Typed atomic memories, not raw transcripts

Memories are stored as **typed atomic facts** (`preference`, `fact`, `decision`,
`recipe`) rather than as raw conversation logs or session summaries.

- **Raw transcripts** don't scale; you'd retrieve them and immediately need a summarization pass.
- **Per-session summaries** are too coarse; you lose the ability to forget one specific preference.
- **Typed atoms** are editable individually (stretch: memory editing), surface differently per type (stretch: memory categories), and are the natural unit for conflict detection.

The `kind` enum is small on purpose. More kinds = more decision fatigue for the agent at write time. Four covers the assignment's "preferences, decisions, facts" plus episodic playbooks (`recipe`).

**The four kinds, and what each is for:**

| Kind | Meaning | Example | Retrieval behavior |
|---|---|---|---|
| `preference` | Stable user preferences — how they want you to work with them. | "prefers tabs over spaces", "Python over Go" | **Always-on**: folded into the LLM-maintained profile blob injected every turn. |
| `fact` | User-asserted facts about themselves — who they are, what they own. | "works at Acme on the data platform team" | **Always-on**: folded into the profile blob. |
| `decision` | Joint conclusions you've reached together — choices already settled. | "we settled on Postgres for storage" | **Semantic only**: pulled in via top-k when relevant to the current turn. |
| `recipe` | Multi-step playbooks the user has shown you — reusable processes. | "flaky-test debugging: (1) rerun 10x, (2) check timing, (3) ..." | **Semantic only**: pulled in via top-k when relevant. |

The split is intentional. **Preferences and facts** are short, stable, and
characterize the user — cheap to keep in the system prompt every turn.
**Decisions and recipes** are episodic and topic-specific — injecting them
every turn would be noise. They surface only when the current message
semantically matches them. See
[retrieval/profile_plus_semantic.py::_regenerate_profile](src/memory_agent/retrieval/profile_plus_semantic.py#L58) for the profile-eligible-kinds split.

In the store layer, all four kinds are equivalent rows — the type difference
is enforced by prompts and by which kinds the profile regenerator reads from,
not by separate tables.

### 2. "Propose, then gate" over "save inline"

The capture path is two-phase: the main LLM's tool calls *propose* edits; nothing
hits the store until they pass an intent-detection LLM call (confidence ≥ 0.8),
a safety filter, and the conflict resolver.

The tradeoff is one extra LLM call per turn-with-writes. The win is a clean
test seam — capture is dumb plumbing, the gates are independently mockable
(see [test_intent_detector.py](tests/test_intent_detector.py)). It also lets
the gates run with a different, cheaper model later without touching the main
agent.

The 0.8 threshold and the structure of the intent prompt reflect a guiding
principle: **false positives are far more expensive than false negatives in a
memory system** — a wrong memory pollutes every future turn, while a missed
memory just means the user repeats themselves once.

### 3. Rebalance-on-write for conflict resolution

When edits land, the conflict resolver groups them by `kind`, then for each
touched kind asks an LLM to produce the merged set from `(existing, proposed)`
and emits a single `ReplaceAll(kind, contents)`. The store applies it
transactionally.

This collapses four stretch goals into one mechanism:
- Dedup ("I prefer Python" + "uses Python" → one entry).
- Contradiction handling ("uses tabs" replaced by "uses spaces").
- Type-aware policy (the prompt sees only one kind at a time).
- Conflict resolution (no separate dedup pass needed).

The naive alternative — last-write-wins by id — would let the memory store
slowly bloat with near-duplicates from paraphrased user statements. See
[test_agent_e2e.py::test_rebalance_replaces_not_appends](tests/test_agent_e2e.py) for the corrected-preference scenario.

`ReplaceAll` is implemented as a **content-diffed swap** ([store/sqlite.py::replace_all](src/memory_agent/store/sqlite.py#L173)): rows whose content already exists are kept by id (preserving `embedding` and `last_used_at`), only genuinely new content gets embedded and inserted, only genuinely removed content is deleted. So an LLM that paraphrases unchanged memories on rebalance doesn't trigger churn — the per-turn diff reflects real semantic change.

**On soft-delete:** an earlier draft included a `superseded_by` column so old
memories could be tombstoned with a pointer to the row that replaced them.
We removed it — the rebalancer never used it (it hard-deletes), and an unused
audit field is just dead weight. If we ever want "show me what this memory
used to say," it goes back in cleanly.

### 4. Profile blob + semantic top-k

Retrieval has two outputs:
- A short **profile blob** — an LLM-maintained summary of stable preferences and facts, regenerated every five turns. It's a stable handoff note that survives every conversation.
- **Top-k semantic results** for this turn's user message, across all memory kinds. We mark each retrieved memory's `last_used_at` so retention policies can prefer "stuff actually used."

Why both: the profile is cheap to inject every turn and captures slow-moving
context (who the user is); top-k catches fast-moving relevance (what they're
asking right now). Loading everything every turn doesn't scale; loading
nothing-by-default means the agent forgets who you are.

### 5. SQLite + numpy embeddings

The store is a single SQLite file with a `BLOB` column holding `float32`
numpy bytes. Cosine similarity is computed in numpy over an in-process scan
of the user's embeddings ([store/sqlite.py::search](src/memory_agent/store/sqlite.py)).
Fine to ~10k memories per user; swap to `sqlite-vec` later under the same Protocol with no caller changes.

Why this over a dedicated vector DB: zero extra processes, the file is the
artifact you back up, and the demo runs fully self-contained.

Why local `sentence-transformers` (MiniLM-L6) over an API embedding service:
the demo should run without a second API key and without network round-trips
per embed. The `Embedder` Protocol means swapping to Voyage/OpenAI later is
one file.

### 6. Sliding window + rolling summary inside long conversations

The session manager keeps the last 20 messages verbatim. When older messages
fall out of the window, they get summarized lazily into a rolling summary
that the agent prepends as a system note. This is independent of the
cross-session memory layer — it's purely for keeping context manageable
*within* a single long-running conversation.

### 7. Layered safety filter (regex → LLM judge)

Two passes before any write:
- **Regex** catches obvious leaks: keys (`sk-ant-...`, `AKIA...`, `gh[pousr]_...`), tokens, credit-card patterns, SSN-like, `password: ...` kv lines, PEM headers.
- **LLM judge** catches natural-language leaks the regex can't (e.g. "my password is hunter2").

Composed via `CompositeSafetyFilter` so individual passes are independently
testable and you can disable the LLM judge in tests with one constructor
arg (see [config.py](src/memory_agent/config.py) → `enable_llm_safety`).


## Tradeoffs

| Choice | Win | Cost |
|---|---|---|
| Inline tool-call capture | Most natural for an LLM agent; the model decides what's worth remembering. | Capture quality couples to the main system prompt — mitigated by the intent-detector gate. |
| Intent-detection LLM gate | Cuts false positives dramatically. | +1 LLM call per turn-with-writes. |
| Rebalance-on-write | Dedup + contradictions + types for free; the store stays clean over time. | +1 LLM call per touched `kind` per write turn. Worst case ~4 extra calls, in practice 1. |
| Local embeddings | Self-contained demo, free, deterministic. | Smaller model, slower batch cold-start, ~80MB on disk. |
| Single SQLite file | Trivial backup, no daemon, no migrations. | In-process cosine; not viable past ~10k memories per user. |
| Profile regenerated every 5 turns | Stable handoff to every future session; cheap mid-session. | If preferences flip mid-session, the profile lags by up to 5 turns; semantic retrieval still surfaces the new memory. |
| LLM-judge safety pass | Catches natural-language leaks. | +1 LLM call per safety-checked edit; can disable for tests/cost. |

---

## Tests

`make test` runs **52 tests** offline using `FakeLLM` (scripted responses) and
`FakeEmbedder` (hash-based deterministic vectors). No API key required.

| File | Coverage |
|---|---|
| [test_store_sqlite.py](tests/test_store_sqlite.py) | CRUD, `replace_all` transactional swap, cosine top-k correctness, persistence across `SQLiteStore` instances, profile roundtrip |
| [test_intent_detector.py](tests/test_intent_detector.py) | Approve/reject paths, threshold enforcement, fail-closed on bad JSON |
| [test_capture_inline.py](tests/test_capture_inline.py) | Tool-call routing, queue clearing, schema shape |
| [test_conflict_rebalance.py](tests/test_conflict_rebalance.py) | One `ReplaceAll` per kind, fallback to naive merge on bad JSON, update/delete routing |
| [test_retrieval.py](tests/test_retrieval.py) | Top-k order, profile caching/refresh cycle, `last_used_at` bump, no-LLM-call when empty |
| [test_safety.py](tests/test_safety.py) | Regex patterns for keys/cards/SSN/etc, normal text passes, edit filtering |
| [test_session_window.py](tests/test_session_window.py) | Window respected, summary triggered on overflow, summary extends |
| [test_agent_e2e.py](tests/test_agent_e2e.py) | **Two Agent instances on the same SQLite file — memory from #1 retrieved in #2** + rebalance replaces (not appends) on contradiction |

---

## What I'd build next

1. **Vector index swap** — `SQLiteVecStore` using the `sqlite-vec` extension under the same Protocol. Drop-in; lets us scale past ~10k memories without changing callers.
2. **Episodic memory layer** — per-session summaries as a third memory channel (alongside the atomic memories and the profile blob). The `end_of_session` capture hook is already in place ([capture/base.py](src/memory_agent/capture/base.py)); just needs an implementation and a third retrieval channel.
3. **Memory provenance** — track which session/turn introduced each memory so the user (or the agent) can audit "where did this come from?" via `/memory show <id>`.
4. **Tunable retention by kind** — `preference` lives forever, `decision` ages out after N sessions of non-use, `recipe` is pinned. Trivial to add via a `retention_policy` keyed on `MemoryKind`.
5. **Background consolidation pass** — periodically have an LLM look at the full memory set for a user and produce a structural cleanup (merge near-duplicates the rebalancer missed, demote rarely-used entries). Runs offline; doesn't add per-turn latency.
6. **Multi-LLM provider** — `OpenAILLM` under the `LLMClient` Protocol. The `Message`/`ToolCall` types are already provider-agnostic.
7. **PII redaction (not just rejection)** — currently `SafetyFilter` drops unsafe edits silently. A richer version would redact the unsafe span and keep the rest of the memory.


## Demo

See [DEMO.md](DEMO.md) for a guided walkthrough of the Streamlit UI — establishing preferences, facts, decisions, and recipes in one session, then opening a new session against the same SQLite file to watch them be recalled.

Launch with `make ui`.
