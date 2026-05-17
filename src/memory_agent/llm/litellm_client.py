"""LiteLLM-backed client.

LiteLLM is a unified front-end over many providers (Gemini, Anthropic, OpenAI,
OpenRouter, Mistral, ...). It uses the model-id prefix to pick the provider
and reads the matching env var for the key:

    model="gemini/gemini-2.5-flash"          → reads GEMINI_API_KEY
    model="anthropic/claude-sonnet-4-5"      → reads ANTHROPIC_API_KEY
    model="openai/gpt-4o-mini"               → reads OPENAI_API_KEY
    model="openrouter/google/gemini-2.5-flash" → reads OPENROUTER_API_KEY

Switching providers is a one-line change in .env (LITELLM_MODEL=...).

The wire format is OpenAI-compatible, so all the tool schemas and message
translation are identical to a pure OpenAI client.
"""
from __future__ import annotations

import json
import logging
import os
import warnings

import litellm

from ..types import Message, ToolCall

# LiteLLM (>=1.81) inherits from OpenAI's Pydantic models without filling
# every field, which makes Pydantic emit noisy "Pydantic serializer warnings"
# from worker threads inside litellm. `warnings.catch_warnings()` isn't
# thread-safe, so we monkey-patch the display function itself — that's a
# global function reference and applies to every thread.
_orig_showwarning = warnings.showwarning

def _filtered_showwarning(message, category, filename, lineno, file=None, line=None):
    if "Pydantic serializer warnings" in str(message):
        return
    _orig_showwarning(message, category, filename, lineno, file, line)

warnings.showwarning = _filtered_showwarning

litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.ERROR)

DEFAULT_MODEL = "groq/openai/gpt-oss-120b"


class LiteLLMClient:
    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("LITELLM_MODEL", DEFAULT_MODEL)

    async def chat(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> Message:
        wire: list[dict] = []
        if system:
            wire.append({"role": "system", "content": system})
        wire.extend(_to_openai(messages))

        kwargs: dict = {
            "model": self.model,
            "messages": wire,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = await litellm.acompletion(**kwargs)
        return _from_openai(resp)


def _to_openai(messages: list[Message]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m.role == "system":
            out.append({"role": "system", "content": m.content})
        elif m.role == "user":
            out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            entry: dict = {"role": "assistant", "content": m.content or None}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in m.tool_calls
                ]
            out.append(entry)
        elif m.role == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "content": m.content,
            })
    return out


def _from_openai(resp) -> Message:
    choice = resp.choices[0].message
    tool_calls: list[ToolCall] = []
    raw_tcs = getattr(choice, "tool_calls", None) or []
    for tc in raw_tcs:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except (json.JSONDecodeError, AttributeError):
            args = {}
        tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
    content = getattr(choice, "content", "") or ""
    return Message(role="assistant", content=content.strip(), tool_calls=tool_calls)
