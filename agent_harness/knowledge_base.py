"""Runbook search backed by Qdrant vector search."""

from __future__ import annotations

import logging
import threading
from typing import Callable

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from agent_harness.config import Settings
from agent_harness.tools import TransientToolError

Embedder = Callable[[list[str]], list[list[float]]]

RUNBOOKS: list[dict[str, str]] = [
    {
        "title": "Payment-api degradation runbook",
        "content": "When payment-api is degraded with high latency or errors: check the payment database "
        "connection pool, recent deploys and the upstream card processor. Roll back the last deploy if "
        "latency rose after it. Open a high severity incident if checkout errors exceed 2%.",
    },
    {
        "title": "Database failover procedure",
        "content": "Database failover: confirm the primary is unhealthy, promote the replica with the "
        "failover script, update the connection endpoint and verify writes. Expect 1-2 minutes of "
        "read-only mode during failover.",
    },
    {
        "title": "Incident severity guide",
        "content": "Severity: critical = full outage or data loss; high = core feature degraded for many "
        "users; medium = partial degradation with workaround; low = minor issue, no customer impact.",
    },
    {
        "title": "On-call escalation policy",
        "content": "On-call escalation: page the primary on-call engineer; if no ack in 10 minutes, page "
        "the secondary; escalate critical incidents to the engineering manager immediately.",
    },
    {
        "title": "Auth-service login failures",
        "content": "Auth-service login failures: check the identity provider status, token signing key "
        "rotation and clock skew. Restart auth-service pods if the token cache is corrupted.",
    },
]


class SearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=200)


class SearchHit(BaseModel):
    title: str
    snippet: str
    score: float


class SearchOutput(BaseModel):
    results: list[SearchHit]


class KnowledgeBase:
    def __init__(
        self, client: QdrantClient, embed: Embedder, collection: str = "runbooks", score_threshold: float = 0.3
    ):
        self.client = client
        self.embed = embed
        self.collection = collection
        self.score_threshold = score_threshold
        self._seed_lock = threading.Lock()  # a timed-out first search may still be seeding when its retry starts

    def _ensure_seeded(self) -> None:
        with self._seed_lock:
            self._seed_if_needed()

    def _seed_if_needed(self) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and self.client.count(self.collection).count > 0:
            return
        texts = [f"{r['title']}. {r['content']}" for r in RUNBOOKS]
        vectors = self.embed(texts)
        if not exists:
            self.client.create_collection(
                self.collection, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE)
            )
        self.client.upsert(
            self.collection,
            points=[PointStruct(id=i, vector=v, payload=r) for i, (v, r) in enumerate(zip(vectors, RUNBOOKS))],
        )

    def warm_up(self) -> None:
        """Best-effort seeding at startup so the first search is not slowed by a cold seed."""
        try:
            self._ensure_seeded()
        except Exception as exc:
            logging.getLogger("agent_harness").warning("knowledge base warm-up failed: %s", exc)

    def search(self, query: str, limit: int = 3) -> SearchOutput:
        try:
            self._ensure_seeded()
            hits = self.client.query_points(
                self.collection, query=self.embed([query])[0], limit=limit, score_threshold=self.score_threshold
            ).points
        except Exception as exc:  # Qdrant or embedding API unavailable: worth a retry
            raise TransientToolError(f"knowledge base unavailable: {exc}") from exc
        return SearchOutput(
            results=[
                SearchHit(title=h.payload["title"], snippet=h.payload["content"][:300], score=round(h.score, 3))
                for h in hits
            ]
        )


def openai_embedder(model: str) -> Embedder:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=model).embed_documents


def default_knowledge_base(settings: Settings) -> KnowledgeBase:
    return KnowledgeBase(
        QdrantClient(url=settings.qdrant_url, timeout=5, check_compatibility=False),
        openai_embedder(settings.embedding_model),
        collection=settings.qdrant_collection,
    )
