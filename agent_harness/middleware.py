"""Custom middleware for what create_agent lacks: time limit, malformed replies, no re-ask after a
rejected incident, tracing. The built-in middleware (approval, call limits, retries) is wired in
harness.build_agent."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import NotRequired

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
        isinstance(m, ToolMessage) and m.name == "create_incident"
        and m.additional_kwargs.get("lc_source") == "hitl_interrupt_decision"
        and m.additional_kwargs.get("lc_data", {}).get("decision") == "reject"
        for m in messages
    )


def needs_approval(request) -> bool:
    """HITL `when` predicate: ask a human only for a call that could actually run.

    Invalid args fail schema validation in the tool node (the body never runs); calls after a
    rejection are blocked by IncidentGuardMiddleware. Deterministic: it is evaluated again on resume.
    """
    try:
        IncidentInput(**request.tool_call["args"])
    except (ValidationError, TypeError):
        return False
    return not rejected_before(request.state["messages"])


TIME_LIMIT_MESSAGE = "Stopped: run time limit exceeded."


class RunDeadlineExceeded(Exception):
    """The run's time budget ran out between model attempts. Never retried."""


class TimeLimitMiddleware(AgentMiddleware):
    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if time.monotonic() <= runtime.context.deadline:
            return None
        runtime.context.tracer.event("limit_hit", limit="time")
        return {"harness_status": "limit_exceeded", "jump_to": "end",
                "messages": [AIMessage(content=TIME_LIMIT_MESSAGE)]}

    def wrap_model_call(self, request, handler):
        """Sits inside ModelRetryMiddleware: each attempt gets only the time left, and no attempt
        starts after the deadline."""
        remaining = request.runtime.context.deadline - time.monotonic()
        if remaining <= 0:
            request.runtime.context.tracer.event("limit_hit", limit="time")
            raise RunDeadlineExceeded(TIME_LIMIT_MESSAGE)
        return handler(request.override(model_settings={**request.model_settings, "timeout": remaining}))


class MalformedResponseGuard(AgentMiddleware):
    """Unparsable tool calls or an empty reply: ask the model again, up to max_retries in a row."""

    state_schema = HarnessState

    def __init__(self, max_retries: int):
        super().__init__()
        self.max_retries = max_retries

    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state, runtime):
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return None
        invalid = bool(last.invalid_tool_calls) and not last.tool_calls
        # .text skips reasoning/refusal blocks, so a reasoning-only reply counts as empty
        empty = not last.text.strip() and not last.tool_calls and not last.invalid_tool_calls
        if not (invalid or empty):
            return {"malformed_count": 0} if state.get("malformed_count") else None
        count = state.get("malformed_count", 0) + 1
        runtime.context.tracer.event("malformed_response", kind="invalid_tool_call" if invalid else "empty",
                                     count=count)
        if count > self.max_retries:
            return {"malformed_count": count, "harness_status": "failed", "jump_to": "end"}
        update = {"malformed_count": count, "jump_to": "model"}
        if empty:  # invalid tool calls already get an error ToolMessage from create_agent
            update["messages"] = [HumanMessage("Your last reply was empty. Reply with a valid tool call or a final answer.")]
        return update


class IncidentGuardMiddleware(AgentMiddleware):
    """After a rejection, block any further create_incident in the run instead of asking again."""

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] != "create_incident" or not rejected_before(request.state["messages"]):
            return handler(request)
        content = ("Blocked: the user rejected incident creation earlier in this run. "
                   "Do not call create_incident again; summarise the situation instead.")
        request.runtime.context.tracer.event("tool_call", tool=call["name"], args=call["args"], tool_call_id=call["id"],
                                             attempt=1, ok=False, output=content, latency_ms=0.0, blocked=True)
        return ToolMessage(content=content, tool_call_id=call["id"], name="create_incident", status="error")


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class TraceMiddleware(AgentMiddleware):
    """Records every model call and every tool attempt (it sits inside the retry middleware)."""

    def __init__(self):
        super().__init__()
        self._attempts: Counter[str] = Counter()  # ponytail: grows per process; tool call ids are unique

    def wrap_model_call(self, request, handler):
        tracer, start = request.runtime.context.tracer, time.perf_counter()
        try:
            response = handler(request)
        except Exception as exc:
            tracer.event("model_call", ok=False, error=f"{type(exc).__name__}: {exc}", latency_ms=_ms(start))
            raise
        ai = next((m for m in getattr(response, "result", [response]) if isinstance(m, AIMessage)), None)
        tracer.event("model_call", ok=True, latency_ms=_ms(start), usage=getattr(ai, "usage_metadata", None),
                     tool_calls=[{"name": c["name"], "args": c["args"]} for c in (ai.tool_calls if ai else [])])
        return response

    def wrap_tool_call(self, request, handler):
        call, tracer, start = request.tool_call, request.runtime.context.tracer, time.perf_counter()
        self._attempts[call["id"]] += 1
        record = {"tool": call["name"], "args": call["args"], "tool_call_id": call["id"],
                  "attempt": self._attempts[call["id"]]}
        try:
            result = handler(request)
        except Exception as exc:
            tracer.event("tool_call", **record, ok=False, error=f"{type(exc).__name__}: {exc}", latency_ms=_ms(start))
            raise
        tracer.event("tool_call", **record, ok=getattr(result, "status", "success") != "error",
                     output=str(getattr(result, "content", result))[:500], latency_ms=_ms(start))
        return result
