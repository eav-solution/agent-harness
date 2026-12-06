"""The three mock tools: Pydantic-validated input and output, a timeout, typed errors.

- Invalid input: rejected by `args_schema`, the tool body never runs, the error goes to the LLM.
- TransientToolError (incl. ToolTimeoutError): retried by ToolRetryMiddleware (read-only tools only).
- ToolException: not retried, returned to the LLM as an error message.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, Field, ValidationError


class TransientToolError(Exception):
    """A temporary failure worth retrying."""


class ToolTimeoutError(TransientToolError):
    pass


# --- schemas -----------------------------------------------------------------

class ServiceStatusInput(BaseModel):
    service_name: str = Field(pattern=r"^[a-z0-9-]{1,50}$", description="Service name, e.g. payment-api")


class ServiceStatusOutput(BaseModel):
    service_name: str
    status: Literal["operational", "degraded", "down"]
    details: str
    checked_at: datetime


class IncidentInput(BaseModel):
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=2000)
    severity: Literal["low", "medium", "high", "critical"]


class IncidentOutput(BaseModel):
    incident_id: str
    status: Literal["created"]
    title: str
    severity: str


class SearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=200)


class SearchHit(BaseModel):
    title: str
    snippet: str
    score: float


class SearchOutput(BaseModel):
    results: list[SearchHit]


# --- mock backend ------------------------------------------------------------

SERVICES = {
    "payment-api": ("degraded", "p99 latency 2.4s (SLO 500ms); error rate 3%"),
    "auth-service": ("operational", "all checks passing"),
    "search-service": ("down", "health check failing on all 3 replicas"),
    "flaky-service": ("operational", "recovered"),  # fails every odd call: shows a retry
    "slow-service": ("operational", "slow"),  # sleeps past the timeout
    "corrupt-service": ("operational", ""),  # returns output that fails validation
}


class MockBackend:
    """All mutable mock state, so each test can start from a fresh one."""

    def __init__(self, slow_seconds: float = 10.0):
        self.slow_seconds = slow_seconds
        self.incidents: list[IncidentOutput] = []
        self._flaky_calls = 0

    def get_service_status(self, service_name: str) -> dict:
        if service_name not in SERVICES:
            raise ToolException(f"unknown service '{service_name}'. Known: {', '.join(SERVICES)}")
        if service_name == "flaky-service":
            self._flaky_calls += 1
            if self._flaky_calls % 2:
                raise TransientToolError("flaky-service: connection reset")
        if service_name == "slow-service":
            time.sleep(self.slow_seconds)
        if service_name == "corrupt-service":
            return {"service_name": service_name, "status": "on-fire"}
        status, details = SERVICES[service_name]
        return {"service_name": service_name, "status": status, "details": details,
                "checked_at": datetime.now(timezone.utc)}

    def create_incident(self, title: str, description: str, severity: str) -> IncidentOutput:
        incident = IncidentOutput(incident_id=f"INC-{len(self.incidents) + 1:04d}", status="created",
                                  title=title, severity=severity)
        self.incidents.append(incident)
        return incident


# --- guard: timeout + output validation --------------------------------------

def guarded(fn: Callable[..., Any], output_model: type[BaseModel], timeout: float,
            side_effect: bool = False) -> Callable[..., dict]:
    """Run fn in its own thread with a timeout, then validate its output against output_model."""

    def run(**kwargs: Any) -> dict:
        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["value"] = fn(**kwargs)
            except BaseException as exc:  # re-raised in the caller's thread
                box["error"] = exc

        worker = threading.Thread(target=target, daemon=True)
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            # ponytail: the thread keeps running after a timeout; fine for mocks, real tools need cancellable I/O
            if side_effect:  # the action may still complete: never retry it
                raise ToolException(f"timed out after {timeout}s; outcome unknown - the action may still "
                                    "complete. Do not retry; tell the user to verify.")
            raise ToolTimeoutError(f"timed out after {timeout}s")
        if "error" in box:
            raise box["error"]
        try:
            return output_model.model_validate(box["value"]).model_dump(mode="json")
        except ValidationError as exc:
            raise ToolException(f"invalid tool output: {exc.errors(include_url=False)}") from None

    return run


def build_tools(timeout: float, backend: MockBackend, kb=None) -> list[BaseTool]:
    def tool(name, fn, input_model, output_model, description, side_effect=False) -> BaseTool:
        return StructuredTool.from_function(guarded(fn, output_model, timeout, side_effect), name=name,
                                            description=description, args_schema=input_model,
                                            handle_tool_error=True)

    tools = [
        tool("get_service_status", backend.get_service_status, ServiceStatusInput, ServiceStatusOutput,
             "Get the current health status (operational/degraded/down) of a service."),
        tool("create_incident", backend.create_incident, IncidentInput, IncidentOutput,
             "Open an incident in the incident management system. Requires human approval. "
             "Only use when there is evidence of a real service problem.", side_effect=True),
    ]
    if kb is not None:
        tools.append(tool("search_knowledge_base", kb.search, SearchInput, SearchOutput,
                          "Search internal runbooks and documentation. Returns up to 3 relevant passages."))
    return tools
