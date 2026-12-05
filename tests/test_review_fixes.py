"""Regression tests for findings from the final whole-branch review."""

import json
import logging
import time
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient

from agent_harness.config import Settings
from agent_harness.harness import Harness
from agent_harness.knowledge_base import KnowledgeBase
from agent_harness.tools import MockBackend, ToolTimeoutError, TransientToolError, build_tools
from tests.conftest import ScriptedModel, call, fake_embed, final

INC = {"title": "payment-api degraded", "description": "p99 latency above 2s for 10 minutes", "severity": "high"}


def test_api_missing_key_exits_cleanly(monkeypatch, capsys):
    from agent_harness import api

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(api, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit) as exc:
        api.create_app()
    assert exc.value.code == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


class SlowCreate(MockBackend):
    def create_incident(self, title, description, severity):
        time.sleep(0.3)
        return super().create_incident(title, description, severity)


def test_timed_out_incident_is_not_retried(settings, kb):
    backend = SlowCreate()
    h = Harness(settings=replace(settings, tool_timeout_seconds=0.2), backend=backend, kb=kb,
                model=ScriptedModel(messages=iter([call("create_incident", INC), final()])))
    r = h.resume(h.start("open incident").run_id, approved=True)
    time.sleep(0.4)  # let the orphaned worker finish
    assert len(backend.incidents) == 1
    assert len(r.history) == 1 and not r.history[0].ok
    assert "outcome unknown" in r.history[0].output


def test_default_model_is_bounded(monkeypatch):
    from agent_harness.harness import default_model

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    m = default_model(Settings(max_seconds=7))
    assert m.request_timeout == 7
    assert m.max_retries == 0


def reasoning_only():  # fresh object each time: a reused message keeps its id and gets deduplicated
    return AIMessage(content=[{"type": "reasoning", "summary": []}])


def test_reasoning_only_reply_is_retried(make_harness):
    r = make_harness([reasoning_only(), final("ok")]).start("x")
    assert r.status == "completed" and r.final_answer == "ok"


def test_reasoning_only_replies_fail(make_harness):
    r = make_harness([reasoning_only(), reasoning_only(), reasoning_only(), final()]).start("x")
    assert r.status == "failed"
    assert r.steps == 3  # malformed replies still count toward the step limit


def test_whitespace_reply_is_retried(make_harness):
    r = make_harness([AIMessage(content="  \n"), final("ok")]).start("x")
    assert r.status == "completed" and r.final_answer == "ok"


def test_failed_run_trace_says_why(make_harness):
    r = make_harness([]).start("x")
    events = [json.loads(line) for line in Path(r.trace_path).read_text().splitlines()]
    finished = events[-1]
    assert finished["type"] == "run_finished" and finished["error"]
    assert any(e["type"] == "model_call" and e["ok"] is False for e in events)


def test_slow_calls_do_not_starve_healthy_tools(settings):
    tools = {t.name: t for t in build_tools(replace(settings, tool_timeout_seconds=0.05), MockBackend(slow_seconds=0.5))}
    for _ in range(10):
        with pytest.raises(ToolTimeoutError):
            tools["get_service_status"].invoke({"service_name": "slow-service"})
    assert tools["get_service_status"].invoke({"service_name": "auth-service"})["status"] == "operational"


def test_blocked_incident_is_recorded(make_harness):
    h = make_harness([call("create_incident", INC, "c1"), call("create_incident", INC, "c2"), final()])
    r = h.resume(h.start("open incident").run_id, approved=False)
    blocked = [x for x in r.history if x.tool == "create_incident"]
    assert len(blocked) == 1 and not blocked[0].ok
    assert "Blocked" in blocked[0].output


def test_seed_retries_after_failed_upsert():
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


def test_api_logs_to_console(make_harness):
    from agent_harness.api import create_app

    create_app(make_harness([final()]))
    assert logging.getLogger("agent_harness").isEnabledFor(logging.INFO)
