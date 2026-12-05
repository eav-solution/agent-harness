import pytest

from agent_harness.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(trace_dir=str(tmp_path), tool_timeout_seconds=0.2, retry_initial_delay=0)


import hashlib
import math
import re

from qdrant_client import QdrantClient


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic hashed bag-of-words embedding (512 dims, L2-normalised). No network."""
    vectors = []
    for text in texts:
        v = [0.0] * 512
        for word in re.findall(r"[a-z0-9-]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors


@pytest.fixture
def kb():
    from agent_harness.knowledge_base import KnowledgeBase

    return KnowledgeBase(QdrantClient(":memory:"), fake_embed)
