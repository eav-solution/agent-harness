"""Harness core: build the agent, then start / resume / get runs."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from agent_harness.config import Settings, load_settings
from agent_harness.knowledge_base import KnowledgeBase, default_knowledge_base
from agent_harness.middleware import (
    IncidentGuardMiddleware,
    MalformedResponseGuard,
    TIME_LIMIT_MESSAGE,
    RunContext,
    RunDeadlineExceeded,
    TimeLimitMiddleware,
    TraceMiddleware,
    needs_approval,
)
from agent_harness.tools import MockBackend, TransientToolError, build_tools
from agent_harness.tracing import Tracer

Status = Literal["running", "awaiting_approval", "completed", "failed", "limit_exceeded"]

SYSTEM_PROMPT = """You are an operations assistant for an engineering team.
- Use get_service_status and search_knowledge_base to gather facts before concluding. Never guess a status.
- Only call create_incident when there is evidence of a real problem and it fits the user's objective.
  Pick the severity using the incident severity guide in the knowledge base.
- create_incident needs human approval. If the user rejects it, do not try again: summarise the situation instead.
- If a tool fails, say so plainly. Finish with a short, clear answer for the user."""


class PendingAction(BaseModel):
    tool: str
    args: dict


class ToolCallRecord(BaseModel):
    tool: str
    args: dict
    attempt: int
    ok: bool
    output: str | None = None
    error: str | None = None
    latency_ms: float


class RunResult(BaseModel):
    run_id: str
    objective: str
    status: Status
    final_answer: str | None
    pending_approval: list[PendingAction]
    history: list[ToolCallRecord]
    steps: int
    trace_path: str


class RunNotFound(KeyError):
    pass


class RunStateError(RuntimeError):
    pass


@dataclass
class _Run:
    objective: str
    tracer: Tracer
    lock: threading.Lock = field(default_factory=threading.Lock)
    error: str | None = None
    timed_out: bool = False


def build_agent(settings: Settings, tools, model: BaseChatModel | None = None):
    # Retries belong to ModelRetryMiddleware, not the SDK. TimeLimitMiddleware lowers the timeout per attempt.
    model = model or init_chat_model(settings.model, timeout=settings.max_seconds, max_retries=0)
    middleware = [
        IncidentGuardMiddleware(),  # outermost tool wrapper: blocks create_incident after a rejection
        HumanInTheLoopMiddleware(
            interrupt_on={"create_incident": {"allowed_decisions": ["approve", "reject"], "when": needs_approval}}
        ),
        # after_model hooks run in reverse order: the limit counts the call before the guard may jump back
        MalformedResponseGuard(settings.max_malformed_retries),
        ModelCallLimitMiddleware(thread_limit=settings.max_steps, exit_behavior="end"),
        ToolCallLimitMiddleware(thread_limit=settings.max_steps * 2, exit_behavior="continue"),
        ModelRetryMiddleware(max_retries=2, on_failure="error", initial_delay=settings.retry_initial_delay,
                             retry_on=lambda exc: not isinstance(exc, RunDeadlineExceeded)),
        TimeLimitMiddleware(),  # inside the retry: caps each attempt at the time left in the run budget
        ToolRetryMiddleware(
            max_retries=settings.tool_max_retries,
            tools=["get_service_status", "search_knowledge_base"],  # read-only; never retry a side effect
            retry_on=(TransientToolError,),
            on_failure="continue",
            initial_delay=settings.retry_initial_delay,
        ),
        TraceMiddleware(),  # innermost: sees every model attempt and every tool attempt
    ]
    return create_agent(model, tools, system_prompt=SYSTEM_PROMPT, middleware=middleware,
                        context_schema=RunContext,
                        checkpointer=InMemorySaver())  # ponytail: in-memory; PostgresSaver to survive restarts


class Harness:
    def __init__(self, settings: Settings | None = None, model: BaseChatModel | None = None,
                 kb: KnowledgeBase | None = None, backend: MockBackend | None = None):
        self.settings = settings or load_settings()
        self.backend = backend or MockBackend()
        self.kb = kb or default_knowledge_base(self.settings)
        tools = build_tools(self.settings.tool_timeout_seconds, self.backend, self.kb)
        self.agent = build_agent(self.settings, tools, model)
        self._runs: dict[str, _Run] = {}

    def warm_up(self) -> None:
        """Index the knowledge base in the background (CLI/API startup)."""
        threading.Thread(target=self.kb.warm_up, daemon=True).start()

    def start(self, objective: str) -> RunResult:
        if not objective.strip():
            raise ValueError("objective must not be empty")
        run_id = uuid.uuid4().hex
        run = self._runs[run_id] = _Run(objective.strip(), Tracer(run_id, self.settings.trace_dir))
        run.tracer.event("run_started", objective=run.objective, model=self.settings.model)
        with run.lock:
            return self._invoke(run_id, run, {"messages": [{"role": "user", "content": run.objective}]})

    def resume(self, run_id: str, approved: bool, comment: str | None = None) -> RunResult:
        run = self._get_run(run_id)
        if not run.lock.acquire(blocking=False):
            raise RunStateError(f"run {run_id} is busy")
        try:
            interrupts = self.agent.get_state(_config(run_id)).interrupts
            if not interrupts:
                raise RunStateError(f"run {run_id} is not awaiting approval")
            actions = interrupts[0].value["action_requests"]
            decision = {"type": "approve"} if approved else {
                "type": "reject", "message": comment or "User declined to create this incident."}
            run.tracer.event("approval_decision", approved=approved, comment=comment, actions=len(actions))
            # ponytail: one decision covers every pending call; per-call decisions if the UI needs them
            return self._invoke(run_id, run, Command(resume={"decisions": [decision] * len(actions)}))
        finally:
            run.lock.release()

    def get(self, run_id: str) -> RunResult:
        run = self._get_run(run_id)
        return self._result(run_id, run, running=run.lock.locked())

    def _get_run(self, run_id: str) -> _Run:
        if run_id not in self._runs:
            raise RunNotFound(run_id)
        return self._runs[run_id]

    def _invoke(self, run_id: str, run: _Run, payload: Any) -> RunResult:
        context = RunContext(run_id, time.monotonic() + self.settings.max_seconds, run.tracer)
        try:
            self.agent.invoke(payload, _config(run_id), context=context)
        except RunDeadlineExceeded:
            run.timed_out = True
        except Exception as exc:  # e.g. the model API is still down after retries: the run fails, not the harness
            run.error = f"{type(exc).__name__}: {exc}"
        result = self._result(run_id, run)
        if result.status == "awaiting_approval":
            run.tracer.event("approval_requested", actions=[a.model_dump() for a in result.pending_approval])
        else:
            run.tracer.event("run_finished", status=result.status, steps=result.steps, error=run.error)
        return result

    def _result(self, run_id: str, run: _Run, running: bool = False) -> RunResult:
        snapshot = self.agent.get_state(_config(run_id))
        values = snapshot.values or {}
        last_ai = next((m for m in reversed(values.get("messages", [])) if isinstance(m, AIMessage)), None)
        pending = [PendingAction(tool=a["name"], args=a["args"])
                   for i in snapshot.interrupts[:1] for a in i.value["action_requests"]]

        if running:
            status: Status = "running"
        elif run.error:
            status = "failed"
        elif run.timed_out:
            status = "limit_exceeded"
        elif pending:
            status = "awaiting_approval"
        elif values.get("harness_status"):  # set by TimeLimitMiddleware / MalformedResponseGuard
            status = values["harness_status"]
        # ponytail: relies on ModelCallLimitMiddleware's message text; own step counter if it changes
        elif last_ai is not None and last_ai.text.startswith("Model call limits exceeded"):
            status = "limit_exceeded"
        else:
            status = "completed"

        if status == "awaiting_approval":
            answer = None
        elif status == "failed":
            answer = f"Run failed: {run.error or 'the model kept returning malformed responses.'}"
        elif run.timed_out:
            answer = TIME_LIMIT_MESSAGE
        else:
            answer = last_ai.text if last_ai is not None else None

        return RunResult(
            run_id=run_id, objective=run.objective, status=status, final_answer=answer, pending_approval=pending,
            history=[ToolCallRecord(**{k: e.get(k) for k in ToolCallRecord.model_fields})
                     for e in run.tracer.events if e["type"] == "tool_call"],
            steps=values.get("thread_model_call_count", 0), trace_path=str(run.tracer.path),
        )


def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}  # one LangGraph thread per run
