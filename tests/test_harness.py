import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from agent_harness.harness import RunNotFound, RunStateError
from tests.conftest import bad_call, call, final

INC = {"title": "payment-api degraded", "description": "p99 latency above 2s for 10 minutes", "severity": "high"}


# --- success -----------------------------------------------------------------

def test_success_completes_with_history_and_trace(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "auth-service"}), final("auth ok")])
    r = h.start("check auth-service")
    assert r.status == "completed"
    assert r.final_answer == "auth ok"
    assert r.steps == 2
    assert [x.tool for x in r.history] == ["get_service_status"]
    assert r.history[0].ok
    types = [json.loads(line)["type"] for line in Path(r.trace_path).read_text().splitlines()]
    assert types[0] == "run_started" and types[-1] == "run_finished" and "tool_call" in types
    assert h.get(r.run_id).status == "completed"


# --- tool failures -----------------------------------------------------------

def test_flaky_tool_is_retried(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "flaky-service"}), final()])
    r = h.start("check flaky-service")
    assert [x.attempt for x in r.history] == [1, 2]
    assert [x.ok for x in r.history] == [False, True]
    assert r.status == "completed"


def test_timeout_exhausts_retries_then_continues(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "slow-service"}), final()])
    r = h.start("check slow-service")
    assert [x.attempt for x in r.history] == [1, 2, 3]
    assert not any(x.ok for x in r.history)
    assert "ToolTimeoutError" in r.history[0].error
    assert r.status == "completed"


def test_unknown_service_not_retried(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "nope"}), final("no such service")])
    r = h.start("check nope")
    assert len(r.history) == 1 and not r.history[0].ok
    assert r.final_answer == "no such service"


def test_unknown_tool_name_returns_error(make_harness):
    h = make_harness([call("delete_everything", {}), final()])
    assert h.start("do something").status == "completed"


def test_invalid_args_reach_llm_as_error(make_harness):
    h = make_harness([call("create_incident", {**INC, "severity": "urgent"}), final()])
    r = h.start("open an incident")
    assert r.status == "completed"
    assert r.pending_approval == []
    assert h.backend.incidents == []


# --- malformed LLM output ----------------------------------------------------

def test_malformed_once_recovers(make_harness):
    assert make_harness([bad_call(), final()]).start("x").status == "completed"


def test_malformed_repeatedly_fails(make_harness):
    r = make_harness([bad_call("1"), bad_call("2"), bad_call("3"), final()]).start("x")
    assert r.status == "failed"


def test_empty_reply_is_retried(make_harness):
    assert make_harness([AIMessage(content=""), final()]).start("x").status == "completed"


# --- approval ----------------------------------------------------------------

def test_incident_requires_approval(make_harness):
    h = make_harness([call("create_incident", INC), final()])
    r = h.start("open an incident for payment-api")
    assert r.status == "awaiting_approval"
    assert r.pending_approval[0].tool == "create_incident"
    assert r.pending_approval[0].args == INC
    assert h.backend.incidents == []


def test_approve_creates_incident(make_harness):
    h = make_harness([call("create_incident", INC), final("created")])
    r = h.start("open an incident for payment-api")
    r = h.resume(r.run_id, approved=True)
    assert r.status == "completed"
    assert len(h.backend.incidents) == 1
    assert r.final_answer == "created"


def test_reject_skips_and_summarises(make_harness):
    h = make_harness([call("create_incident", INC), final("not created, summary...")])
    r = h.start("open an incident for payment-api")
    r = h.resume(r.run_id, approved=False, comment="not now")
    assert r.status == "completed"
    assert h.backend.incidents == []
    assert r.final_answer == "not created, summary..."


def test_no_second_prompt_after_reject(make_harness):
    h = make_harness([call("create_incident", INC, "c1"), call("create_incident", INC, "c2"), final()])
    r = h.start("open an incident")
    assert r.status == "awaiting_approval"
    r = h.resume(r.run_id, approved=False)
    assert r.status == "completed"
    assert h.backend.incidents == []


def test_two_incidents_one_decision(make_harness):
    two = AIMessage(
        content="",
        tool_calls=[
            {"name": "create_incident", "args": INC, "id": "a"},
            {"name": "create_incident", "args": {**INC, "title": "search-service down"}, "id": "b"},
        ],
    )
    h = make_harness([two, final()])
    r = h.start("open incidents")
    assert r.status == "awaiting_approval" and len(r.pending_approval) == 2
    r = h.resume(r.run_id, approved=True)
    assert r.status == "completed"
    assert len(h.backend.incidents) == 2


def test_resume_errors(make_harness):
    h = make_harness([final()])
    with pytest.raises(RunNotFound):
        h.resume("missing", approved=True)
    r = h.start("x")
    with pytest.raises(RunStateError):
        h.resume(r.run_id, approved=True)
    with pytest.raises(RunNotFound):
        h.get("missing")


# --- limits & errors ---------------------------------------------------------

def test_step_limit(make_harness):
    loop = [call("get_service_status", {"service_name": "auth-service"}, f"c{i}") for i in range(20)]
    r = make_harness(loop, max_steps=3).start("loop forever")
    assert r.status == "limit_exceeded"
    assert r.steps == 3


def test_time_limit(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "slow-service"}), final()],
                     max_seconds=0.1, tool_max_retries=0)
    assert h.start("check slow-service").status == "limit_exceeded"


def test_empty_objective_rejected(make_harness):
    with pytest.raises(ValueError):
        make_harness([final()]).start("   ")


def test_model_error_marks_failed(make_harness):
    r = make_harness([]).start("x")
    assert r.status == "failed"
    assert r.final_answer.startswith("Run failed")
