"""search_knowledge_base backend: knowledge_base/*.md indexed in Qdrant."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from agent_harness.config import Settings
from agent_harness.tools import SearchHit, SearchOutput, TransientToolError

Embedder = Callable[[list[str]], list[list[float]]]


def load_documents(directory: str) -> list[dict[str, str]]:
    """One document per *.md file: first line = title (leading '#' dropped), the rest = content."""
    documents = []
    for path in sorted(Path(directory).glob("*.md")):
        title, _, content = path.read_text(encoding="utf-8").partition("\n")
        documents.append({"doc_id": path.stem, "title": title.lstrip("#").strip(), "content": content.strip()})
    if not documents:
        raise FileNotFoundError(f"no *.md documents in {Path(directory).resolve()}")
    return documents


class KnowledgeBase:
    def __init__(self, client: QdrantClient, embed: Embedder, collection: str = "knowledge_base",
                 knowledge_base_dir: str = "knowledge_base", score_threshold: float = 0.3,
                 embedding_model: str = ""):
        self.client, self.embed, self.collection = client, embed, collection
        self.score_threshold = score_threshold
        # the model name is part of the payload, so switching embedding models re-indexes too
        self.documents = [{**d, "embedding_model": embedding_model} for d in load_documents(knowledge_base_dir)]
        self._seed_lock = threading.Lock()  # a timed-out first search may still be seeding when its retry starts
        self._indexed = False  # checked once per process; reset when a search fails

    def _ensure_indexed(self) -> None:
        with self._seed_lock:
            if not self._indexed:
                self._index()
                self._indexed = True

    def _index(self) -> None:
        """(Re-)index when the stored payloads differ from the files: a file was added, removed or edited."""
        exists = self.client.collection_exists(self.collection)
        # scroll returns points ordered by id = position in self.documents; +1 catches a removed file
        stored = self.client.scroll(self.collection, limit=len(self.documents) + 1)[0] if exists else []
        if [p.payload for p in stored] == self.documents:
            return
        vectors = self.embed([f"{d['title']}. {d['content']}" for d in self.documents])
        if exists:
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config=VectorParams(
            size=len(vectors[0]), distance=Distance.COSINE))
        self.client.upsert(self.collection, points=[
            PointStruct(id=i, vector=v, payload=d) for i, (v, d) in enumerate(zip(vectors, self.documents))])

    def warm_up(self) -> None:
        """Best-effort indexing at startup, so the first search is not slowed down."""
        try:
            self._ensure_indexed()
        except Exception as exc:
            logging.getLogger("agent_harness").warning("knowledge base warm-up failed: %s", exc)

    def search(self, query: str) -> SearchOutput:
        try:
            self._ensure_indexed()
            hits = self.client.query_points(self.collection, query=self.embed([query])[0], limit=3,
                                            score_threshold=self.score_threshold).points
        except Exception as exc:  # Qdrant or the embedding API is down: worth a retry
            self._indexed = False  # the collection may be gone: check it again on the retry
            raise TransientToolError(f"knowledge base unavailable: {exc}") from exc
        return SearchOutput(results=[
            SearchHit(title=h.payload["title"], snippet=h.payload["content"][:1500], score=round(h.score, 3))
            for h in hits])


def default_knowledge_base(settings: Settings) -> KnowledgeBase:
    from langchain_openai import OpenAIEmbeddings

    return KnowledgeBase(QdrantClient(url=settings.qdrant_url, timeout=5, check_compatibility=False),
                         OpenAIEmbeddings(model=settings.embedding_model).embed_documents,
                         collection=settings.qdrant_collection, knowledge_base_dir=settings.knowledge_base_dir,
                         embedding_model=settings.embedding_model)
