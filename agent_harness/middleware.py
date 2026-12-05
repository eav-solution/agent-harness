"""Custom middleware: time limit, malformed-response guard, incident guard, tracing.

The built-in middleware (approval, call limits, retries) is wired in harness.build_agent.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from agent_harness.tools import IncidentInput
from agent_harness.tracing import Tracer


@dataclass
class RunContext:
    """Passed on every invoke (start and each resume), so each gets its own time budget."""

    run_id: str
    deadline: float  # time.monotonic() value
    tracer: Tracer


class HarnessState(AgentState):
    harness_status: NotRequired[str]  # "failed" | "limit_exceeded"
    malformed_count: NotRequired[int]


def rejected_before(messages: list) -> bool:
    """True if the user already rejected a create_incident call in this run."""
    return any(
        isinstance(m, ToolMessage)
        and m.name == "create_incident"
        and m.additional_kwargs.get("lc_source") == "hitl_interrupt_decision"
        and m.additional_kwargs.get("lc_data", {}).get("decision") == "reject"
        for m in messages
    )


def needs_approval(request: Any) -> bool:
    """HITL `when` predicate: ask a human only for calls that could actually run.

    Invalid args go straight to the tool node (schema validation returns the error to the
    LLM, the tool body never runs). Calls after a rejection go to IncidentGuardMiddleware,
    which blocks them. Must be deterministic: it is evaluated again on resume.
    """
    try:
        IncidentInput(**request.tool_call["args"])
    except (ValidationError, TypeError):
        return False
    return not rejected_before(request.state["messages"])


class TimeLimitMiddleware(AgentMiddleware):
    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime) -> dict[str, Any] | None:
        if time.monotonic() <= runtime.context.deadline:
            return None
        runtime.context.tracer.event("limit_hit", limit="time")
        return {
            "harness_status": "limit_exceeded",
            "messages": [AIMessage(content="Stopped: run time limit exceeded.")],
            "jump_to": "end",
        }


class MalformedResponseGuard(AgentMiddleware):
    state_schema = HarnessState

    def __init__(self, max_retries: int):
        super().__init__()
        self.max_retries = max_retries

    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state, runtime) -> dict[str, Any] | None:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return None
        invalid = bool(last.invalid_tool_calls) and not last.tool_calls
        # .text ignores reasoning/refusal blocks (OpenAI Responses API content), so those count as empty
        empty = not last.text.strip() and not last.tool_calls and not last.invalid_tool_calls
        if not (invalid or empty):
            return {"malformed_count": 0} if state.get("malformed_count") else None
        count = state.get("malformed_count", 0) + 1
        runtime.context.tracer.event("malformed_response", kind="invalid_tool_call" if invalid else "empty", count=count)
        if count > self.max_retries:
            return {"malformed_count": count, "harness_status": "failed", "jump_to": "end"}
        update: dict[str, Any] = {"malformed_count": count, "jump_to": "model"}
        if empty:  # invalid tool calls get an error ToolMessage from create_agent itself
            update["messages"] = [
                HumanMessage(content="Your last reply was empty. Reply with a valid tool call or a final answer.")
            ]
        return update


class IncidentGuardMiddleware(AgentMiddleware):
    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] == "create_incident" and rejected_before(request.state["messages"]):
            content = (
                "Blocked: the user rejected incident creation earlier in this run. "
                "Do not call create_incident again; summarise the situation instead."
            )
            request.runtime.context.tracer.event(
                "tool_call", tool=call["name"], args=call["args"], tool_call_id=call["id"],
                attempt=1, ok=False, output=content, latency_ms=0.0, blocked=True,
            )
            return ToolMessage(content=content, tool_call_id=call["id"], name="create_incident", status="error")
        return handler(request)


class TraceMiddleware(AgentMiddleware):
    """Records every model call and every tool attempt (placed inside the retry middleware)."""

    def __init__(self):
        super().__init__()
        self._attempts: Counter[str] = Counter()

    def wrap_model_call(self, request, handler):
        start = time.perf_counter()
        try:
            response = handler(request)
        except Exception as exc:
            request.runtime.context.tracer.event(
                "model_call", ok=False, error=f"{type(exc).__name__}: {exc}",
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )
            raise
        messages = getattr(response, "result", [response])
        ai = next((m for m in messages if isinstance(m, AIMessage)), None)
        request.runtime.context.tracer.event(
            "model_call",
            ok=True,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            tool_calls=[{"name": c["name"], "args": c["args"]} for c in (ai.tool_calls if ai else [])],
            usage=getattr(ai, "usage_metadata", None),
        )
        return response

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        tracer: Tracer = request.runtime.context.tracer
        # ponytail: attempt counter lives on the middleware instance; ids are unique per call
        self._attempts[call["id"]] += 1
        record = {"tool": call["name"], "args": call["args"], "tool_call_id": call["id"],
                  "attempt": self._attempts[call["id"]]}
        start = time.perf_counter()
        try:
            result = handler(request)
        except Exception as exc:
            tracer.event("tool_call", **record, ok=False, error=f"{type(exc).__name__}: {exc}",
                         latency_ms=round((time.perf_counter() - start) * 1000, 1))
            raise
        ok = getattr(result, "status", "success") != "error"
        tracer.event("tool_call", **record, ok=ok, output=str(getattr(result, "content", result))[:500],
                     latency_ms=round((time.perf_counter() - start) * 1000, 1))
        return result
