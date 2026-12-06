"""Real-LLM smoke test. Skipped unless OPENAI_API_KEY is set. Uses in-memory Qdrant (no Docker)."""

import os

import pytest
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()
pytestmark = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")


def test_live_status_question(tmp_path):
    from dataclasses import replace

    from agent_harness.config import load_settings
    from agent_harness.harness import Harness
    from langchain_openai import OpenAIEmbeddings

    from agent_harness.knowledge_base import KnowledgeBase

    settings = replace(load_settings(), trace_dir=str(tmp_path))
    kb = KnowledgeBase(QdrantClient(":memory:"), OpenAIEmbeddings(model=settings.embedding_model).embed_documents)
    r = Harness(settings=settings, kb=kb).start("What is the current status of auth-service?")
    assert r.status == "completed"
    assert "get_service_status" in [h.tool for h in r.history]
    assert r.final_answer
