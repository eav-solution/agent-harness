import pytest

from agent_harness.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(trace_dir=str(tmp_path), tool_timeout_seconds=0.2, retry_initial_delay=0)
