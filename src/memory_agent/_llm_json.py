"""Helpers for parsing the JSON payloads LLMs emit alongside prose."""
from __future__ import annotations

import json
import re

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict:
    """Extract and parse the first JSON object embedded in `text`.

    Raises ValueError if no `{...}` block is found, or json.JSONDecodeError if
    the block is malformed. Callers should treat both as a parse failure.
    """
    m = _JSON_BLOCK.search(text)
    if not m:
        raise ValueError(f"no JSON object found in: {text!r}")
    return json.loads(m.group(0))
