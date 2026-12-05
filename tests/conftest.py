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


from dataclasses import replace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedModel(GenericFakeChatModel):
    """Returns pre-scripted AIMessages in order; ignores tool binding."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name: str, args: dict, id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


def final(text: str = "done") -> AIMessage:
    return AIMessage(content=text)


def bad_call(id: str = "b1") -> AIMessage:
    return AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "get_service_status", "args": "{oops", "id": id, "error": "bad json", "type": "invalid_tool_call"}
        ],
    )


@pytest.fixture
def make_harness(settings, kb):
    from agent_harness.harness import Harness
    from agent_harness.tools import MockBackend

    def factory(responses, **overrides):
        return Harness(
            settings=replace(settings, **overrides),
            model=ScriptedModel(messages=iter(responses)),
            kb=kb,
            backend=MockBackend(slow_seconds=0.5),
        )

    return factory
