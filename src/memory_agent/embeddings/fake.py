"""Deterministic embedder for tests.

Hashes the text to a stable pseudo-random vector. Strings with overlapping
tokens get correlated vectors so cosine similarity reflects token overlap —
good enough for the retrieval tests.
"""
from __future__ import annotations

import hashlib
import math


def _token_vec(token: str, dim: int) -> list[float]:
    h = hashlib.sha256(token.encode()).digest()
    # Repeat hash bytes to reach `dim` floats in [-1, 1]
    out: list[float] = []
    i = 0
    while len(out) < dim:
        b = h[i % len(h)]
        out.append((b / 127.5) - 1.0)
        i += 1
    return out


class FakeEmbedder:
    def __init__(self, dim: int = 32):
        self.dim = dim

    async def embed(self, text: str) -> list[float]:
        tokens = text.lower().split() or [""]
        acc = [0.0] * self.dim
        for tok in tokens:
            v = _token_vec(tok, self.dim)
            for i in range(self.dim):
                acc[i] += v[i]
        norm = math.sqrt(sum(x * x for x in acc)) or 1.0
        return [x / norm for x in acc]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]
