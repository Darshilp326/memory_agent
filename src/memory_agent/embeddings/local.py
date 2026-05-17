"""Local sentence-transformers embedder.

Default: all-MiniLM-L6-v2 (384-dim). Runs entirely on CPU; no API calls.
We pick local over Voyage/OpenAI to keep the demo self-contained.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading

# Silence HF Hub / sentence-transformers chatter — we just need a tiny open
# model. Set env vars before the sentence_transformers import.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

_MODEL_CACHE: dict[str, object] = {}
_LOCK = threading.Lock()


class _SilenceStderr:
    """OS-level stderr redirect — catches prints from native libs too."""
    def __enter__(self):
        sys.stderr.flush()
        self._devnull = os.open(os.devnull, os.O_WRONLY)
        self._saved = os.dup(2)
        os.dup2(self._devnull, 2)
        return self
    def __exit__(self, *exc):
        sys.stderr.flush()
        os.dup2(self._saved, 2)
        os.close(self._devnull)
        os.close(self._saved)


def _load(model_name: str):
    with _LOCK:
        if model_name not in _MODEL_CACHE:
            with _SilenceStderr():
                from sentence_transformers import SentenceTransformer
                _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
        return _MODEL_CACHE[model_name]


class LocalEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = _load(model_name)
        # sentence-transformers renamed this method; prefer the new name.
        get_dim = getattr(self._model, "get_embedding_dimension",
                          self._model.get_sentence_embedding_dimension)
        self.dim = int(get_dim())

    async def embed(self, text: str) -> list[float]:
        vecs = await asyncio.to_thread(self._model.encode, [text], normalize_embeddings=True)
        return [float(x) for x in vecs[0]]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = await asyncio.to_thread(self._model.encode, texts, normalize_embeddings=True)
        return [[float(x) for x in v] for v in vecs]
