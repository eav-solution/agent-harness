from agent_harness.config import load_settings


def test_defaults(monkeypatch):
    for k in ["MODEL", "MAX_STEPS", "MAX_SECONDS", "TOOL_TIMEOUT_SECONDS", "TOOL_MAX_RETRIES"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("agent_harness.config.load_dotenv", lambda *a, **k: None)
    s = load_settings()
    assert s.model == "openai:gpt-6-luna"
    assert s.max_steps == 10
    assert s.max_seconds == 60.0
    assert s.tool_timeout_seconds == 5.0
    assert s.tool_max_retries == 2


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MAX_STEPS", "3")
    monkeypatch.setenv("MODEL", "openai:other")
    monkeypatch.setenv("MAX_SECONDS", "1.5")
    s = load_settings()
    assert s.max_steps == 3
    assert s.model == "openai:other"
    assert s.max_seconds == 1.5
