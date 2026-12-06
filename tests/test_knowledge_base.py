"""search_knowledge_base: retrieval, (re-)indexing and failure handling, on in-memory Qdrant."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from agent_harness.knowledge_base import KnowledgeBase
from agent_harness.tools import MockBackend, TransientToolError, build_tools
from tests.conftest import fake_embed


class Down:
    def collection_exists(self, name):
        raise ConnectionError("connection refused")


def test_search(kb):
    assert kb.search("payment-api degraded latency").results[0].title.lower().startswith("payment-api")
    hit = kb.search("ransomware host evidence ransom note").results[0]  # a HuggingFace runbook
    assert hit.title == "Ransomware host evidence" and "Do not run unknown decryptors" in hit.snippet
    assert kb.search("zebra violin pancake").results == []


def test_search_tool_validates_input(kb):
    tool = {t.name: t for t in build_tools(0.2, MockBackend(), kb)}["search_knowledge_base"]
    assert tool.invoke({"query": "database failover"})["results"][0]["title"].startswith("Database failover")
    with pytest.raises(ValidationError):
        tool.invoke({"query": ""})


def test_backend_down_is_transient_and_warm_up_never_raises():
    with pytest.raises(TransientToolError):
        KnowledgeBase(Down(), fake_embed).search("anything")
    KnowledgeBase(Down(), fake_embed).warm_up()  # logs a warning, does not raise


def test_indexes_all_documents(kb):
    kb.warm_up()
    assert kb.client.count(kb.collection).count == len(kb.documents) == 34  # 6 ops + 28 from HuggingFace


def test_reindexes_when_files_change(tmp_path):
    client = QdrantClient(":memory:")
    (tmp_path / "a.md").write_text("# Disk full\nFree space on /var before restarting the service.")
    KnowledgeBase(client, fake_embed, knowledge_base_dir=str(tmp_path)).warm_up()

    (tmp_path / "b.md").write_text("# Cache flush\nFlush the redis cache when stale prices show up.")
    kb = KnowledgeBase(client, fake_embed, knowledge_base_dir=str(tmp_path))  # next restart sees the new file
    assert kb.search("redis cache stale prices").results[0].title == "Cache flush"

    (tmp_path / "b.md").unlink()
    KnowledgeBase(client, fake_embed, knowledge_base_dir=str(tmp_path)).warm_up()
    assert client.count("knowledge_base").count == 1


def test_reindexes_when_embedding_model_changes(tmp_path):
    client, calls = QdrantClient(":memory:"), []
    (tmp_path / "a.md").write_text("# Disk full\nFree space on /var before restarting the service.")

    def embed(texts):
        calls.append(len(texts))
        return fake_embed(texts)

    for model in ["small", "small", "large"]:  # the second start changes nothing: no re-index
        KnowledgeBase(client, embed, knowledge_base_dir=str(tmp_path), embedding_model=model).warm_up()
    assert calls == [1, 1]


def test_concurrent_first_searches_index_once():
    def slow_embed(texts):
        time.sleep(0.2)  # a timed-out first search may still be indexing when its retry starts
        return fake_embed(texts)

    kb = KnowledgeBase(QdrantClient(":memory:"), slow_embed)
    with ThreadPoolExecutor(2) as pool:
        assert all(r.results for r in pool.map(lambda _: kb.search("database failover"), range(2)))


def test_index_recovers_after_failed_upsert():
    class FlakyUpsert:
        def __init__(self):
            self.inner, self.failed = QdrantClient(":memory:"), False

        def upsert(self, *a, **k):
            if not self.failed:
                self.failed = True
                raise ConnectionError("dropped")
            return self.inner.upsert(*a, **k)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    kb = KnowledgeBase(FlakyUpsert(), fake_embed)
    with pytest.raises(TransientToolError):
        kb.search("database failover")
    assert kb.search("database failover").results


def test_empty_folder_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        KnowledgeBase(None, fake_embed, knowledge_base_dir=str(tmp_path))
