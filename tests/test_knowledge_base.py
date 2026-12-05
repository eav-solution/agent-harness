import pytest
from pydantic import ValidationError

from agent_harness.knowledge_base import KnowledgeBase
from agent_harness.tools import MockBackend, TransientToolError, build_tools
from tests.conftest import fake_embed


def test_search_finds_relevant_runbook(kb):
    out = kb.search("payment-api degraded latency")
    assert out.results
    assert out.results[0].title.lower().startswith("payment-api")
    assert len(out.results) <= 3


def test_search_unrelated_returns_empty(kb):
    assert kb.search("zebra violin pancake").results == []


def test_qdrant_down_is_transient():
    class Down:
        def collection_exists(self, name):
            raise ConnectionError("connection refused")

    with pytest.raises(TransientToolError):
        KnowledgeBase(Down(), fake_embed).search("anything")


def test_search_tool_registered(settings, kb):
    tools = {t.name: t for t in build_tools(settings, MockBackend(), kb=kb)}
    out = tools["search_knowledge_base"].invoke({"query": "database failover"})
    assert out["results"][0]["title"].lower().startswith("database failover")
    with pytest.raises(ValidationError):
        tools["search_knowledge_base"].invoke({"query": ""})
