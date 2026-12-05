import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from agent_harness.middleware import needs_approval, rejected_before
from agent_harness.tracing import Tracer

VALID = {"title": "payment-api degraded", "description": "p99 latency above 2s", "severity": "high"}


def hitl_reject(call_id="c1"):
    return ToolMessage(
        content="User rejected the tool call",
        name="create_incident",
        tool_call_id=call_id,
        status="error",
        additional_kwargs={"lc_source": "hitl_interrupt_decision", "lc_data": {"decision": "reject"}},
    )


def test_tracer_writes_jsonl(tmp_path):
    tracer = Tracer("run1", str(tmp_path / "traces"))
    tracer.event("run_started", objective="x")
    tracer.event("run_finished", status="completed")
    lines = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    assert [e["type"] for e in lines] == ["run_started", "run_finished"]
    assert all(e["run_id"] == "run1" and "ts" in e for e in lines)
    assert len(tracer.events) == 2


def test_rejected_before_detects_hitl_reject():
    assert rejected_before([AIMessage(content=""), hitl_reject()])
    plain_error = ToolMessage(content="bad args", name="create_incident", tool_call_id="c1", status="error")
    assert not rejected_before([plain_error])
    assert not rejected_before([])


def request(args, messages):
    return SimpleNamespace(tool_call={"name": "create_incident", "args": args, "id": "c9"}, state={"messages": messages})


def test_needs_approval():
    assert needs_approval(request(VALID, []))
    assert not needs_approval(request({**VALID, "severity": "urgent"}, []))
    assert not needs_approval(request(VALID, [hitl_reject()]))
