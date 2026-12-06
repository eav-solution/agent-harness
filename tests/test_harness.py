"""Agent loop end to end with a scripted LLM: success, tool failures, malformed replies, approval, limits."""

import json
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from agent_harness.harness import RunNotFound, RunStateError, build_agent
from agent_harness.tools import MockBackend
from tests.conftest import INC, ScriptedModel, bad_call, call, final


def trace(result) -> list[dict]:
    return [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]


# --- success -----------------------------------------------------------------

def test_success_completes_with_history_and_trace(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "auth-service"}), final("auth ok")])
    r = h.start("check auth-service")
    assert (r.status, r.final_answer, r.steps) == ("completed", "auth ok", 2)
    assert [(x.tool, x.ok) for x in r.history] == [("get_service_status", True)]
    types = [e["type"] for e in trace(r)]
    assert types[0] == "run_started" and types[-1] == "run_finished" and "tool_call" in types
    assert h.get(r.run_id).status == "completed"


# --- tool failures -----------------------------------------------------------

def test_transient_error_is_retried(make_harness):
    r = make_harness([call("get_service_status", {"service_name": "flaky-service"}), final()]).start("x")
    assert [(x.attempt, x.ok) for x in r.history] == [(1, False), (2, True)]
    assert r.status == "completed"


def test_timeout_exhausts_retries_then_continues(make_harness):
    r = make_harness([call("get_service_status", {"service_name": "slow-service"}), final()]).start("x")
    assert [(x.attempt, x.ok) for x in r.history] == [(1, False), (2, False), (3, False)]
    assert "ToolTimeoutError" in r.history[0].error
    assert r.status == "completed"


def test_permanent_error_is_not_retried(make_harness):
    r = make_harness([call("get_service_status", {"service_name": "nope"}), final("no such service")]).start("x")
    assert len(r.history) == 1 and not r.history[0].ok
    assert r.final_answer == "no such service"


def test_unknown_tool_name_returns_error(make_harness):
    assert make_harness([call("delete_everything", {}), final()]).start("x").status == "completed"


def test_model_error_marks_run_failed(make_harness):
    r = make_harness([]).start("x")  # the scripted model has nothing left to say: it raises
    assert r.status == "failed" and r.final_answer.startswith("Run failed")
    finished = trace(r)[-1]
    assert finished["type"] == "run_finished" and finished["error"]


# --- malformed LLM replies ---------------------------------------------------

def reasoning_only():  # a fresh message each time: a reused one keeps its id and is deduplicated
    return AIMessage(content=[{"type": "reasoning", "summary": []}])


@pytest.mark.parametrize("bad", [bad_call, lambda: AIMessage(content="  \n"), reasoning_only])
def test_malformed_reply_once_recovers(make_harness, bad):
    r = make_harness([bad(), final("ok")]).start("x")
    assert (r.status, r.final_answer) == ("completed", "ok")


@pytest.mark.parametrize("bad", [bad_call, reasoning_only])
def test_malformed_reply_repeatedly_fails(make_harness, bad):
    r = make_harness([bad(), bad(), bad(), final()]).start("x")
    assert r.status == "failed"
    assert r.steps == 3  # malformed replies still count toward the step limit


# --- approval ----------------------------------------------------------------

def test_incident_requires_approval(make_harness):
    h = make_harness([call("create_incident", INC), final()])
    r = h.start("open an incident for payment-api")
    assert r.status == "awaiting_approval"
    assert (r.pending_approval[0].tool, r.pending_approval[0].args) == ("create_incident", INC)
    assert h.backend.incidents == []


def test_approve_creates_incident(make_harness):
    h = make_harness([call("create_incident", INC), final("created")])
    r = h.resume(h.start("open an incident").run_id, approved=True)
    assert (r.status, r.final_answer, len(h.backend.incidents)) == ("completed", "created", 1)


def test_reject_skips_and_summarises(make_harness):
    h = make_harness([call("create_incident", INC), final("not created, summary...")])
    r = h.resume(h.start("open an incident").run_id, approved=False, comment="not now")
    assert (r.status, r.final_answer, h.backend.incidents) == ("completed", "not created, summary...", [])


def test_no_second_prompt_after_reject(make_harness):
    h = make_harness([call("create_incident", INC, "c1"), call("create_incident", INC, "c2"), final()])
    r = h.resume(h.start("open an incident").run_id, approved=False)
    assert r.status == "completed" and h.backend.incidents == []
    blocked = [x for x in r.history if x.tool == "create_incident"]
    assert len(blocked) == 1 and "Blocked" in blocked[0].output


def test_invalid_incident_args_never_reach_approval(make_harness):
    h = make_harness([call("create_incident", {**INC, "severity": "urgent"}), final()])
    r = h.start("open an incident")
    assert (r.status, r.pending_approval, h.backend.incidents) == ("completed", [], [])


def test_one_decision_covers_parallel_incidents(make_harness):
    two = AIMessage(content="", tool_calls=[
        {"name": "create_incident", "args": INC, "id": "a"},
        {"name": "create_incident", "args": {**INC, "title": "search-service down"}, "id": "b"}])
    h = make_harness([two, final()])
    r = h.start("open incidents")
    assert r.status == "awaiting_approval" and len(r.pending_approval) == 2
    assert h.resume(r.run_id, approved=True).status == "completed" and len(h.backend.incidents) == 2


def test_timed_out_incident_is_not_retried(make_harness):
    class SlowCreate(MockBackend):
        def create_incident(self, **kwargs):
            time.sleep(0.3)
            return super().create_incident(**kwargs)

    h = make_harness([call("create_incident", INC), final()], backend=SlowCreate())
    r = h.resume(h.start("open incident").run_id, approved=True)
    time.sleep(0.4)  # let the orphaned worker finish
    assert len(h.backend.incidents) == 1  # created once, never twice
    assert len(r.history) == 1 and "outcome unknown" in r.history[0].output


def test_resume_errors(make_harness):
    h = make_harness([final()])
    with pytest.raises(RunNotFound):
        h.resume("missing", approved=True)
    with pytest.raises(RunStateError):  # the run completed, nothing to approve
        h.resume(h.start("x").run_id, approved=True)


# --- execution limits --------------------------------------------------------

def test_step_limit(make_harness):
    loop = [call("get_service_status", {"service_name": "auth-service"}, f"c{i}") for i in range(20)]
    r = make_harness(loop, max_steps=3).start("loop forever")
    assert (r.status, r.steps) == ("limit_exceeded", 3)


def test_time_limit(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "slow-service"}), final()],
                     max_seconds=0.1, tool_max_retries=0)
    assert h.start("x").status == "limit_exceeded"


def test_time_limit_stops_model_retries(make_harness):
    class SlowFail(ScriptedModel):
        def _generate(self, *args, **kwargs):
            time.sleep(0.15)
            raise TimeoutError("model timed out")

    h = make_harness([], max_seconds=0.1)
    h.agent = build_agent(h.settings, [], SlowFail(messages=iter([])))
    r = h.start("x")
    assert (r.status, r.final_answer) == ("limit_exceeded", "Stopped: run time limit exceeded.")
    assert sum(e["type"] == "model_call" for e in trace(r)) == 1  # no retry after the deadline
