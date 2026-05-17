from __future__ import annotations

import pytest

from memory_agent.embeddings.fake import FakeEmbedder
from memory_agent.llm.fake import FakeLLM
from memory_agent.store.sqlite import SQLiteStore


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "memory.db")


@pytest.fixture
def store(db_path):
    s = SQLiteStore(db_path)
    yield s
    s.close()


@pytest.fixture
def fake_embedder():
    return FakeEmbedder(dim=32)


@pytest.fixture
def fake_llm():
    return FakeLLM()
