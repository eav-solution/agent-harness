"""Runbook search backed by Qdrant vector search."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from agent_harness.config import Settings
from agent_harness.tools import TransientToolError

Embedder = Callable[[list[str]], list[list[float]]]


def load_documents(directory: str) -> list[dict[str, str]]:
    """One document per *.md file: the first line is the title (a leading '#' is dropped), the rest is the content."""
    documents = []
    for path in sorted(Path(directory).glob("*.md")):
        title, _, content = path.read_text(encoding="utf-8").partition("\n")
        documents.append({"doc_id": path.stem, "title": title.lstrip("#").strip(), "content": content.strip()})
    if not documents:
        raise FileNotFoundError(f"no *.md documents in {Path(directory).resolve()}")
    return documents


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
        self,
        client: QdrantClient,
        embed: Embedder,
        collection: str = "knowledge_base",
        score_threshold: float = 0.3,
        knowledge_base_dir: str = "knowledge_base",
    ):
        self.client = client
        self.embed = embed
        self.collection = collection
        self.score_threshold = score_threshold
        self.documents = load_documents(knowledge_base_dir)
        self._seed_lock = threading.Lock()  # a timed-out first search may still be seeding when its retry starts

    def _ensure_seeded(self) -> None:
        """Index the knowledge base files; re-index when a file was added, removed or edited."""
        with self._seed_lock:
            exists = self.client.collection_exists(self.collection)
            # scroll returns points ordered by id = position in self.documents; +1 catches a removed file
            stored = self.client.scroll(self.collection, limit=len(self.documents) + 1)[0] if exists else []
            if [p.payload for p in stored] == self.documents:
                return
            vectors = self.embed([f"{r['title']}. {r['content']}" for r in self.documents])
            if exists:
                self.client.delete_collection(self.collection)
            self.client.create_collection(
                self.collection, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE)
            )
            self.client.upsert(
                self.collection,
                points=[
                    PointStruct(id=i, vector=v, payload=r) for i, (v, r) in enumerate(zip(vectors, self.documents))
                ],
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
                SearchHit(title=h.payload["title"], snippet=h.payload["content"][:1500], score=round(h.score, 3))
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
        knowledge_base_dir=settings.knowledge_base_dir,
    )
