"""Tool input/output validation and the mock behaviours, without the agent loop."""

import pytest
from pydantic import ValidationError

from agent_harness.tools import MockBackend, ToolTimeoutError, TransientToolError, build_tools
from tests.conftest import INC


def tools(backend=None, timeout=0.2):
    return {t.name: t for t in build_tools(timeout, backend or MockBackend(slow_seconds=0.5))}


def status(service_name, **kw):
    return tools(**kw)["get_service_status"].invoke({"service_name": service_name})


def test_status_ok():
    out = status("payment-api")
    assert (out["service_name"], out["status"]) == ("payment-api", "degraded") and "checked_at" in out


def test_invalid_input_rejected_by_schema():
    with pytest.raises(ValidationError):
        status("Bad Name!")
    backend = MockBackend()
    with pytest.raises(ValidationError):
        tools(backend)["create_incident"].invoke({**INC, "severity": "urgent"})
    assert backend.incidents == []


def test_invalid_output_rejected():
    out = status("corrupt-service")  # status "on-fire" is not in the output schema
    assert isinstance(out, str) and "invalid tool output" in out


def test_unknown_service_is_an_error_for_the_llm():
    out = status("nope")
    assert isinstance(out, str) and "unknown service" in out


def test_flaky_fails_then_succeeds():
    t = tools()["get_service_status"]
    with pytest.raises(TransientToolError):
        t.invoke({"service_name": "flaky-service"})
    assert t.invoke({"service_name": "flaky-service"})["status"] == "operational"


def test_slow_calls_time_out_without_starving_other_tools():
    t = tools(timeout=0.05)["get_service_status"]
    for _ in range(10):
        with pytest.raises(ToolTimeoutError):
            t.invoke({"service_name": "slow-service"})
    assert t.invoke({"service_name": "auth-service"})["status"] == "operational"


def test_create_incident():
    backend = MockBackend()
    out = tools(backend)["create_incident"].invoke(INC)
    assert (out["incident_id"], out["status"], len(backend.incidents)) == ("INC-0001", "created", 1)
