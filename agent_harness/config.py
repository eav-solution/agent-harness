"""Settings: each field can be overridden by the environment variable of the same name in upper case."""

import os
from dataclasses import dataclass, fields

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
    return Settings(**{f.name: f.type(os.environ[f.name.upper()])
                       for f in fields(Settings) if os.getenv(f.name.upper())})


def missing_api_key() -> str | None:
    return None if os.getenv("OPENAI_API_KEY") else "OPENAI_API_KEY is not set (see .env.example)"
