from dataclasses import replace

import pytest
from pydantic import ValidationError

from agent_harness.tools import MockBackend, ToolTimeoutError, TransientToolError, build_tools


def tools_by_name(settings, backend):
    return {t.name: t for t in build_tools(settings, backend)}


def test_status_ok(settings):
    tools = tools_by_name(settings, MockBackend())
    out = tools["get_service_status"].invoke({"service_name": "payment-api"})
    assert out["service_name"] == "payment-api"
    assert out["status"] == "degraded"
    assert "checked_at" in out


def test_unknown_service_returns_error_text(settings):
    tools = tools_by_name(settings, MockBackend())
    out = tools["get_service_status"].invoke({"service_name": "nope"})
    assert isinstance(out, str) and "unknown service" in out


def test_bad_service_name_rejected_by_schema(settings):
    tools = tools_by_name(settings, MockBackend())
    with pytest.raises(ValidationError):
        tools["get_service_status"].invoke({"service_name": "Bad Name!"})


def test_flaky_fails_then_succeeds(settings):
    tools = tools_by_name(settings, MockBackend())
    with pytest.raises(TransientToolError):
        tools["get_service_status"].invoke({"service_name": "flaky-service"})
    out = tools["get_service_status"].invoke({"service_name": "flaky-service"})
    assert out["status"] == "operational"


def test_slow_service_times_out(settings):
    tools = tools_by_name(replace(settings, tool_timeout_seconds=0.1), MockBackend(slow_seconds=0.3))
    with pytest.raises(ToolTimeoutError):
        tools["get_service_status"].invoke({"service_name": "slow-service"})


def test_corrupt_output_rejected(settings):
    tools = tools_by_name(settings, MockBackend())
    out = tools["get_service_status"].invoke({"service_name": "corrupt-service"})
    assert isinstance(out, str) and "invalid tool output" in out


def test_create_incident_valid(settings):
    backend = MockBackend()
    tools = tools_by_name(settings, backend)
    out = tools["create_incident"].invoke(
        {"title": "payment-api degraded", "description": "p99 latency above 2s", "severity": "high"}
    )
    assert out["incident_id"] == "INC-0001"
    assert out["status"] == "created"
    assert len(backend.incidents) == 1


def test_create_incident_bad_severity(settings):
    backend = MockBackend()
    tools = tools_by_name(settings, backend)
    with pytest.raises(ValidationError):
        tools["create_incident"].invoke(
            {"title": "payment-api degraded", "description": "p99 latency above 2s", "severity": "urgent"}
        )
    assert backend.incidents == []
