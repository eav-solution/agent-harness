"""Mock operations tools with validated inputs/outputs, timeouts and typed errors.

Error policy:
- TransientToolError (incl. ToolTimeoutError) -> retried by ToolRetryMiddleware.
- ToolException -> not retried; returned to the LLM as an error ToolMessage.
- Pydantic ValidationError on input -> the tool body never runs; error goes to the LLM.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Literal

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, Field, ValidationError

from agent_harness.config import Settings

if TYPE_CHECKING:
    from agent_harness.knowledge_base import KnowledgeBase


class TransientToolError(Exception):
    """A temporary failure worth retrying."""


class ToolTimeoutError(TransientToolError):
    """The tool did not finish within the configured timeout."""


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


SERVICES: dict[str, tuple[str, str]] = {
    "payment-api": ("degraded", "p99 latency 2.4s (SLO 500ms); error rate 3%"),
    "auth-service": ("operational", "all checks passing"),
    "search-service": ("down", "health check failing on all 3 replicas"),
}


class MockBackend:
    """Holds all mutable mock state so tests can create a fresh one."""

    def __init__(self, slow_seconds: float = 10.0):
        self.slow_seconds = slow_seconds
        self.incidents: list[IncidentOutput] = []
        self._flaky_calls = 0

    def get_service_status(self, service_name: str) -> dict:
        now = datetime.now(timezone.utc)
        if service_name == "flaky-service":
            self._flaky_calls += 1
            if self._flaky_calls % 2 == 1:  # every odd call fails, so one retry always succeeds
                raise TransientToolError("flaky-service: connection reset")
            return {"service_name": service_name, "status": "operational", "details": "recovered", "checked_at": now}
        if service_name == "slow-service":
            time.sleep(self.slow_seconds)
            return {"service_name": service_name, "status": "operational", "details": "slow", "checked_at": now}
        if service_name == "corrupt-service":
            return {"service_name": service_name, "status": "on-fire"}
        if service_name not in SERVICES:
            known = ", ".join([*SERVICES, "flaky-service", "slow-service", "corrupt-service"])
            raise ToolException(f"unknown service '{service_name}'. Known: {known}")
        status, details = SERVICES[service_name]
        return {"service_name": service_name, "status": status, "details": details, "checked_at": now}

    def create_incident(self, title: str, description: str, severity: str) -> IncidentOutput:
        incident = IncidentOutput(
            incident_id=f"INC-{len(self.incidents) + 1:04d}", status="created", title=title, severity=severity
        )
        self.incidents.append(incident)
        return incident


def _call_with_timeout(fn: Callable[..., Any], kwargs: dict, timeout: float) -> Any:
    """Run fn in its own daemon thread so a hung call can never starve other tools."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn(**kwargs)
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True, name="tool")
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        # ponytail: the thread keeps running after a timeout; fine for mocks,
        # real tools should use cancellable I/O (async + asyncio.wait_for).
        raise ToolTimeoutError(f"timed out after {timeout}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def guarded(fn: Callable[..., Any], output_model: type[BaseModel], timeout: float) -> Callable[..., dict]:
    """Run fn with a timeout and validate its output against output_model."""

    def run(**kwargs: Any) -> dict:
        raw = _call_with_timeout(fn, kwargs, timeout)
        try:
            return output_model.model_validate(raw).model_dump(mode="json")
        except ValidationError as exc:
            raise ToolException(f"invalid tool output: {exc.errors(include_url=False)}") from None

    return run


def _no_timeout_retry(fn: Callable[..., dict]) -> Callable[..., dict]:
    """For side-effecting tools: a timeout means the outcome is unknown, so never retry it."""

    def run(**kwargs: Any) -> dict:
        try:
            return fn(**kwargs)
        except ToolTimeoutError as exc:
            raise ToolException(
                f"{exc}; outcome unknown - the action may still complete. Do not retry; tell the user to verify."
            ) from None

    return run


def build_tools(settings: Settings, backend: MockBackend, kb: KnowledgeBase | None = None) -> list[BaseTool]:
    timeout = settings.tool_timeout_seconds
    tools: list[BaseTool] = [
        StructuredTool.from_function(
            guarded(backend.get_service_status, ServiceStatusOutput, timeout),
            name="get_service_status",
            description="Get the current health status (operational/degraded/down) of a service.",
            args_schema=ServiceStatusInput,
            handle_tool_error=True,
        ),
        StructuredTool.from_function(
            _no_timeout_retry(guarded(backend.create_incident, IncidentOutput, timeout)),
            name="create_incident",
            description=(
                "Open an incident in the incident management system. Requires human approval. "
                "Only use when there is evidence of a real service problem."
            ),
            args_schema=IncidentInput,
            handle_tool_error=True,
        ),
    ]
    if kb is not None:
        from agent_harness.knowledge_base import SearchInput, SearchOutput

        tools.append(
            StructuredTool.from_function(
                guarded(lambda query: kb.search(query), SearchOutput, timeout),
                name="search_knowledge_base",
                description="Search internal runbooks and documentation. Returns up to 3 relevant passages.",
                args_schema=SearchInput,
                handle_tool_error=True,
            )
        )
    return tools
