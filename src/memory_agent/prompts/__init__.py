"""Prompt template loader."""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=None)
def load(name: str) -> str:
    """Return the contents of a .md prompt template by stem name."""
    return (files(__package__) / f"{name}.md").read_text()
