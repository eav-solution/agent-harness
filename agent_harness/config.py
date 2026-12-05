"""Settings loaded from environment variables (and a local .env file)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    model: str = "openai:gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "knowledge_base"
    knowledge_base_dir: str = "knowledge_base"
    max_steps: int = 10
    max_seconds: float = 60.0
    tool_timeout_seconds: float = 5.0
    tool_max_retries: int = 2
    retry_initial_delay: float = 1.0
    max_malformed_retries: int = 2
    trace_dir: str = "traces"


def load_settings() -> Settings:
    load_dotenv()  # never overrides variables already set in the environment
    d = Settings()

    def env(name: str, default, cast=str):
        value = os.getenv(name)
        return default if value in (None, "") else cast(value)

    return Settings(
        model=env("MODEL", d.model),
        embedding_model=env("EMBEDDING_MODEL", d.embedding_model),
        qdrant_url=env("QDRANT_URL", d.qdrant_url),
        qdrant_collection=env("QDRANT_COLLECTION", d.qdrant_collection),
        knowledge_base_dir=env("KNOWLEDGE_BASE_DIR", d.knowledge_base_dir),
        max_steps=env("MAX_STEPS", d.max_steps, int),
        max_seconds=env("MAX_SECONDS", d.max_seconds, float),
        tool_timeout_seconds=env("TOOL_TIMEOUT_SECONDS", d.tool_timeout_seconds, float),
        tool_max_retries=env("TOOL_MAX_RETRIES", d.tool_max_retries, int),
        trace_dir=env("TRACE_DIR", d.trace_dir),
    )


API_KEY_ERROR = "OPENAI_API_KEY is not set (see .env.example)"


def has_api_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))
