# Agent Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An ops-assistant agent harness (CLI + HTTP API) on `langchain.agents.create_agent`, with validated mock tools, approval before `create_incident`, step/time limits, retries, malformed-response handling and JSONL traces.

**Architecture:** One `Harness` core (`start` / `resume` / `get`) wraps a `create_agent` graph with built-in middleware (HITL, call limits, retries) plus four small custom middleware (time limit, malformed guard, incident guard, trace). CLI and FastAPI are thin shells over `Harness`. Tests inject a scripted fake chat model and an in-memory Qdrant with a fake embedder — no network.

**Tech Stack:** Python ≥3.11, langchain ≥1.5, langgraph ≥1.2, langchain-openai, qdrant-client, FastAPI, Pydantic v2, python-dotenv, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-agent-harness-design.md`

## Global Constraints

- Use `from langchain.agents import create_agent`. Never `langgraph.prebuilt.create_react_agent`.
- LLM via `init_chat_model(settings.model)`; default `MODEL=openai:gpt-6-luna`.
- Defaults: `MAX_STEPS=10`, `MAX_SECONDS=60`, `TOOL_TIMEOUT_SECONDS=5`, `TOOL_MAX_RETRIES=2`, `EMBEDDING_MODEL=text-embedding-3-small`, `QDRANT_URL=http://localhost:6333`, `QDRANT_COLLECTION=runbooks`.
- Severity enum exactly `low | medium | high | critical`. Status enum exactly `running | awaiting_approval | completed | failed | limit_exceeded`.
- HITL `allowed_decisions` = `["approve", "reject"]` only, batched mode: one user decision applies to every pending `create_incident` call in that turn.
- No path may execute `create_incident` without an `approve` decision. After a reject, `create_incident` is never shown for approval again in the same run.
- Tests never touch the network and need neither an API key nor Docker (Qdrant `":memory:"` + fake embedder).
- Settings via `python-dotenv` + `os.getenv`; no pydantic-settings. No docker-compose. README in English, short.
- Mark deliberate shortcuts with a `# ponytail:` comment naming the ceiling.

## Verified library facts (langchain 1.5.2 / langgraph 1.2.25 — checked in a spike)

- `create_agent(model, tools, *, system_prompt, middleware, context_schema, checkpointer)`. Middleware: `wrap_*` nest with first in list = outermost; `after_model` hooks run in reverse list order.
- `InterruptOnConfig` supports `when: Callable[[ToolCallRequest], bool]`; `request.tool_call["args"]` and `request.state["messages"]` are available. It runs again on resume and must return the same answer. If it returns `False`, the call skips approval and goes to the tool node.
- An interrupted invoke returns `{"__interrupt__": ...}`. `agent.get_state(cfg).interrupts[0].value["action_requests"]` is a list of `{"name", "args", "description"}`. Resume with `agent.invoke(Command(resume={"decisions": [{"type": "approve"} | {"type": "reject", "message": str}]}), cfg, context=...)`, one decision per action request.
- The reject `ToolMessage` has `status="error"` and `additional_kwargs == {"lc_source": "hitl_interrupt_decision", "lc_data": {"decision": "reject"}}`.
- Tool args failing `args_schema` produce an error `ToolMessage` automatically (the tool body never runs). A tool built with `handle_tool_error=True` that raises `ToolException` produces an error `ToolMessage`. Other exceptions propagate through `ToolRetryMiddleware` (`retry_on` match → retry, then `on_failure="continue"` → error `ToolMessage`; no match → re-raised).
- An `AIMessage` with only `invalid_tool_calls` ends the loop unless middleware jumps. On the next model call, `create_agent` itself inserts an error `ToolMessage` for each invalid call.
- `@hook_config(can_jump_to=["model", "end"])` on `before_model` / `after_model`. Returning `{"jump_to": "end", ...}` works. Custom state fields go in `state_schema = <AgentState subclass>` on the middleware and appear in `agent.get_state(cfg).values`.
- `ModelCallLimitMiddleware(thread_limit=N, exit_behavior="end")` stores `thread_model_call_count` in state and, on hitting the limit, appends an `AIMessage` whose content starts with `"Model call limits exceeded"`.
- `GenericFakeChatModel(messages=iter([...]))` works with `create_agent` once `bind_tools` is overridden to return `self`.
- Qdrant: `collection_exists`, `create_collection(name, vectors_config=VectorParams(size, distance=Distance.COSINE))`, `upsert(name, points=[PointStruct(...)])`, `query_points(name, query=vec, limit, score_threshold).points`.

## Review Focus

1. **`OPENAI_API_KEY` missing** when starting the CLI or API → one clear error line and exit code 2, no stack trace. Test in Task 6.
2. **Qdrant server not running** → `search_knowledge_base` returns a tool error to the LLM (retried as transient) and the run still completes. Test in Task 3.
3. **Approval sent for a run that is not waiting** (already completed, sent twice, unknown id) → API 409 / 404, nothing re-executes. Test in Task 6.
4. **Empty or whitespace-only objective** → API 422, CLI exits non-zero with a message, no LLM call. Tests in Task 5 (core) and Task 6 (API).
5. **Two `create_incident` calls in one model turn** → one prompt, one decision applies to both: approve creates both, reject creates none. Test in Task 5.

---

### Task 1: Project skeleton + settings

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `agent_harness/__init__.py` (empty), `agent_harness/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` (frozen dataclass) and `load_settings() -> Settings`.

```python
@dataclass(frozen=True)
class Settings:
    model: str = "openai:gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "runbooks"
    max_steps: int = 10
    max_seconds: float = 60.0
    tool_timeout_seconds: float = 5.0
    tool_max_retries: int = 2
    retry_initial_delay: float = 1.0   # tests set 0
    max_malformed_retries: int = 2
    trace_dir: str = "traces"
```

- [ ] **Step 1: `git init`, write `pyproject.toml`** (package `agent-harness`, `requires-python = ">=3.11"`; deps `langchain>=1.5`, `langchain-core>=1.9`, `langgraph>=1.2`, `langchain-openai>=1.8`, `qdrant-client>=1.15`, `fastapi>=0.115`, `uvicorn>=0.30`, `pydantic>=2.7`, `python-dotenv>=1.0`; optional `dev = ["pytest>=8", "httpx>=0.27"]`; `[tool.pytest.ini_options] testpaths = ["tests"]`). `.gitignore`: `.env`, `.venv/`, `__pycache__/`, `traces/`, `*.egg-info/`. `.env.example` copies spec section 5.5 (`OPENAI_API_KEY=`, `MODEL`, `MAX_STEPS`, `MAX_SECONDS`, `TOOL_TIMEOUT_SECONDS`, `TOOL_MAX_RETRIES`, `EMBEDDING_MODEL`, `QDRANT_URL`, `QDRANT_COLLECTION`).

- [ ] **Step 2: Create venv and install**

Run: `uv venv && uv pip install -e ".[dev]"` (or `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`)
Expected: install succeeds.

- [ ] **Step 3: Write the failing test**

```python
def test_defaults(monkeypatch):
    for k in ["MODEL", "MAX_STEPS", "MAX_SECONDS", "TOOL_TIMEOUT_SECONDS", "TOOL_MAX_RETRIES"]:
        monkeypatch.delenv(k, raising=False)
    s = load_settings()
    assert s.model == "openai:gpt-6-luna" and s.max_steps == 10 and s.max_seconds == 60.0

def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MAX_STEPS", "3")
    monkeypatch.setenv("MODEL", "openai:other")
    s = load_settings()
    assert s.max_steps == 3 and s.model == "openai:other"
```

- [ ] **Step 4: Run, expect FAIL** — `pytest tests/test_config.py -v` → ImportError.

- [ ] **Step 5: Implement `load_settings()`** — `load_dotenv()` (does not override existing env), then build `Settings` from `os.getenv` with the dataclass defaults, casting int/float.

- [ ] **Step 6: Run, expect PASS.**

- [ ] **Step 7: Commit** — `git add -A && git commit -m "chore: project skeleton and settings"`

---

### Task 2: Mock tools — service status + incident (validation, timeout, errors)

**Files:**
- Create: `agent_harness/tools.py`, `tests/conftest.py` (fixture `settings(tmp_path) -> Settings(trace_dir=str(tmp_path), tool_timeout_seconds=0.2, retry_initial_delay=0)`; grows in Tasks 3 and 5)
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `Settings` (Task 1).
- Produces:

```python
class TransientToolError(Exception): ...          # retried by ToolRetryMiddleware
class ToolTimeoutError(TransientToolError): ...

class ServiceStatusInput(BaseModel):  service_name: str = Field(pattern=r"^[a-z0-9-]{1,50}$")
class ServiceStatusOutput(BaseModel): service_name: str; status: Literal["operational", "degraded", "down"]; details: str; checked_at: datetime
class IncidentInput(BaseModel):       title: str = Field(min_length=5, max_length=120); description: str = Field(min_length=10, max_length=2000); severity: Literal["low", "medium", "high", "critical"]
class IncidentOutput(BaseModel):      incident_id: str; status: Literal["created"]; title: str; severity: str

class MockBackend:                     # all mutable mock state lives here
    def __init__(self, slow_seconds: float = 10.0): ...
    incidents: list[IncidentOutput]
    def get_service_status(self, service_name: str) -> dict: ...
    def create_incident(self, title: str, description: str, severity: str) -> IncidentOutput: ...

def guarded(fn: Callable[..., Any], output_model: type[BaseModel], timeout: float) -> Callable[..., dict]: ...
def build_tools(settings: Settings, backend: MockBackend, kb: "KnowledgeBase | None" = None) -> list[BaseTool]: ...
```

Mock data (`get_service_status`) — note: `flaky-service` deviates slightly from the spec's "first call of each run" to "every odd call", which needs no per-run state and still guarantees one failure followed by one success: `payment-api` degraded, `auth-service` operational, `search-service` down. `flaky-service`: odd-numbered calls (1st, 3rd, …) raise `TransientToolError`, even ones return operational, so a retry always succeeds. `slow-service` sleeps `slow_seconds`. `corrupt-service` returns `{"service_name": "corrupt-service", "status": "on-fire"}`, which fails the output model. Any other name raises `ToolException(f"unknown service '{name}'. Known: ...")`. Incident ids are `INC-0001`, `INC-0002`, ….

`guarded`: runs `fn` in a module-level `ThreadPoolExecutor`, `future.result(timeout=timeout)` → `ToolTimeoutError` on timeout (`# ponytail:` the thread keeps running; fine for mocks). It validates the return value with `output_model.model_validate`. A `ValidationError` raises `ToolException("invalid tool output: ...")`. It returns `model_dump(mode="json")`.

`build_tools` returns `StructuredTool.from_function(..., name=..., description=..., args_schema=..., handle_tool_error=True)` for `get_service_status` and `create_incident`, plus `search_knowledge_base` when `kb` is given (wired in Task 3). Descriptions are short, telling the LLM when to use each tool.

- [ ] **Step 1: Write failing tests**

```python
def tools_by_name(settings, backend): return {t.name: t for t in build_tools(settings, backend)}

def test_status_ok():                       # payment-api -> degraded, validated dict
def test_unknown_service_returns_error_text():   # tool.invoke({"service_name": "nope"}) returns str containing "unknown service" (handle_tool_error)
def test_bad_service_name_rejected_by_schema():  # pytest.raises(ValidationError) on invoke({"service_name": "Bad Name!"})
def test_flaky_fails_then_succeeds():       # first invoke raises TransientToolError, second returns status "operational"
def test_slow_service_times_out():          # Settings(tool_timeout_seconds=0.1), MockBackend(slow_seconds=0.3) -> raises ToolTimeoutError
def test_corrupt_output_rejected():         # result str contains "invalid tool output"
def test_create_incident_valid():           # returns incident_id "INC-0001"; backend.incidents has 1
def test_create_incident_bad_severity():    # pytest.raises(ValidationError) for severity="urgent"; backend.incidents empty
```

Write each body with those exact inputs and assertions.

- [ ] **Step 2: Run, expect FAIL** — `pytest tests/test_tools.py -v`.
- [ ] **Step 3: Implement `tools.py`** per Interfaces.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: mock service-status and incident tools with validation and timeout`

---

### Task 3: Knowledge base on Qdrant

**Files:**
- Create: `agent_harness/knowledge_base.py`
- Modify: `agent_harness/tools.py` (add `search_knowledge_base` tool to `build_tools`)
- Modify: `tests/conftest.py` (add fake embedder + `kb` fixture)
- Test: `tests/test_knowledge_base.py`

**Interfaces:**
- Consumes: `TransientToolError`, `guarded` (Task 2).
- Produces:

```python
Embedder = Callable[[list[str]], list[list[float]]]
RUNBOOKS: list[dict[str, str]]         # 5 items {"title", "content"}: payment-api degradation, database failover, incident severity guide, on-call escalation, auth-service login failures
class SearchInput(BaseModel):  query: str = Field(min_length=1, max_length=200)
class SearchHit(BaseModel):    title: str; snippet: str; score: float
class SearchOutput(BaseModel): results: list[SearchHit]
class KnowledgeBase:
    def __init__(self, client: QdrantClient, embed: Embedder, collection: str = "runbooks", score_threshold: float = 0.3): ...
    def search(self, query: str, limit: int = 3) -> SearchOutput: ...
def openai_embedder(model: str) -> Embedder: ...   # OpenAIEmbeddings(model=model).embed_documents
def default_knowledge_base(settings: Settings) -> KnowledgeBase: ...  # QdrantClient(url=settings.qdrant_url) + openai_embedder
```

`search` seeds the collection on first use if `collection_exists` is false (vector size = `len(embed(["probe"])[0])`, cosine, one point per runbook, payload `title`/`content`). Results are filtered by `score_threshold`. `snippet` is the first 300 chars of content. Any exception from the client or the embedder is re-raised as `TransientToolError(f"knowledge base unavailable: {exc}")`.

`tests/conftest.py`: `fake_embed(texts) -> list[list[float]]`, a deterministic hashed bag-of-words (lowercase word tokens, `hashlib.md5(word) % 64` buckets, L2-normalised), and fixture `kb()` returning `KnowledgeBase(QdrantClient(":memory:"), fake_embed)`.

- [ ] **Step 1: Write failing tests**

```python
def test_search_finds_relevant_runbook(kb):
    out = kb.search("payment-api degraded latency")
    assert out.results and out.results[0].title.lower().startswith("payment-api")

def test_search_unrelated_returns_empty(kb):
    assert kb.search("zebra violin pancake").results == []

def test_qdrant_down_is_transient():
    class Down:                               # stub client
        def collection_exists(self, name): raise ConnectionError("refused")
    with pytest.raises(TransientToolError):
        KnowledgeBase(Down(), fake_embed).search("anything")

def test_search_tool_registered(settings, kb):   # build_tools(..., kb=kb) contains "search_knowledge_base"; invoke({"query": ""}) raises ValidationError
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement `knowledge_base.py`; add `search_knowledge_base` to `build_tools` via `guarded(kb.search wrapper returning SearchOutput, SearchOutput, timeout)`.** Make sure the runbook text shares words with the test queries ("payment-api", "degraded", "latency").
- [ ] **Step 4: Run, expect PASS** — `pytest tests/test_knowledge_base.py tests/test_tools.py -v`.
- [ ] **Step 5: Commit** — `feat: qdrant-backed knowledge base search`

---

### Task 4: Tracer + custom middleware

**Files:**
- Create: `agent_harness/tracing.py`, `agent_harness/middleware.py`
- Test: `tests/test_middleware.py`

**Interfaces:**
- Produces:

```python
# tracing.py
class Tracer:
    def __init__(self, run_id: str, trace_dir: str): ...   # path = Path(trace_dir) / f"{run_id}.jsonl", mkdir parents
    path: Path
    events: list[dict]
    def event(self, type: str, **data) -> None: ...         # appends {"ts": iso8601, "run_id", "type", **data} to events + file; logger.info one short line

# middleware.py
@dataclass
class RunContext:
    run_id: str
    deadline: float        # time.monotonic() value
    tracer: Tracer

class HarnessState(AgentState):
    harness_status: NotRequired[str]     # "failed" | "limit_exceeded"
    malformed_count: NotRequired[int]

def rejected_before(messages: list) -> bool: ...   # any ToolMessage name=="create_incident" with additional_kwargs lc_source=="hitl_interrupt_decision" and lc_data.decision=="reject"
def needs_approval(request: ToolCallRequest) -> bool: ...  # IncidentInput validates args AND not rejected_before(request.state["messages"])

class TimeLimitMiddleware(AgentMiddleware):        # before_model, can_jump_to=["end"]
class MalformedResponseGuard(AgentMiddleware):     # __init__(max_retries: int); after_model, can_jump_to=["model", "end"]
class IncidentGuardMiddleware(AgentMiddleware):    # wrap_tool_call
class TraceMiddleware(AgentMiddleware):            # wrap_model_call + wrap_tool_call
```

Behavior:
- `TimeLimitMiddleware`: if `time.monotonic() > runtime.context.deadline`, return `{"harness_status": "limit_exceeded", "messages": [AIMessage("Stopped: run time limit exceeded.")], "jump_to": "end"}`.
- `MalformedResponseGuard` (state_schema `HarnessState`) checks the last message:
  - `invalid_tool_calls` and no `tool_calls` → `malformed_count += 1`, `jump_to: "model"`. `create_agent` adds the error ToolMessage itself.
  - Empty (no content, no tool calls, no invalid calls) → same, plus append `HumanMessage("Your last reply was empty. Reply with a valid tool call or a final answer.")`.
  - Once the count exceeds `max_retries` → `{"harness_status": "failed", "jump_to": "end"}`.
  - Any valid reply resets the count to 0.
  - Emit a `malformed_response` trace event via `runtime.context.tracer`.
- `IncidentGuardMiddleware`: for `create_incident`, when `rejected_before(request.state["messages"])` is true, return `ToolMessage("Blocked: the user rejected incident creation earlier in this run. Do not call create_incident again; summarise the situation instead.", tool_call_id=..., name="create_incident", status="error")` without calling the handler. Otherwise `handler(request)`.
- `TraceMiddleware`:
  - `wrap_model_call` emits `model_call` with `latency_ms`, the requested tool calls (`[{name, args}]`) and `usage` (from `usage_metadata` if present).
  - `wrap_tool_call` emits `tool_call` with `tool`, `args`, `tool_call_id`, `attempt` (counter per `tool_call_id`, starting at 1), `ok` (False on exception or ToolMessage `status=="error"`), `output` (str, truncated to 500) or `error`, `latency_ms`. Exceptions are re-raised after recording.
  - Get the tracer from `request.runtime.context.tracer`.

- [ ] **Step 1: Write failing tests** (unit-level; full-graph behavior is tested in Task 5)

```python
def test_tracer_writes_jsonl(tmp_path):      # two events -> file has 2 JSON lines with run_id and type; tracer.events len 2
def test_rejected_before_detects_hitl_reject():  # ToolMessage with lc_source/lc_data reject -> True; plain error ToolMessage -> False
def test_needs_approval():                   # valid args + no reject -> True; severity "urgent" -> False; valid args after a reject -> False
```

For `needs_approval`, build a minimal object with `.tool_call` and `.state` (e.g. `types.SimpleNamespace`).

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement `tracing.py` and `middleware.py`.**
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: tracer and custom middleware`

---

### Task 5: Harness core + end-to-end tests with a scripted model

**Files:**
- Create: `agent_harness/harness.py`
- Modify: `tests/conftest.py`
- Test: `tests/test_harness.py`

**Interfaces:**
- Consumes: everything above.
- Produces:

```python
Status = Literal["running", "awaiting_approval", "completed", "failed", "limit_exceeded"]
class PendingAction(BaseModel):  tool: str; args: dict
class ToolCallRecord(BaseModel): tool: str; args: dict; attempt: int; ok: bool; output: str | None = None; error: str | None = None; latency_ms: float
class RunResult(BaseModel):
    run_id: str; objective: str; status: Status; final_answer: str | None
    pending_approval: list[PendingAction]; history: list[ToolCallRecord]; steps: int; trace_path: str
class RunNotFound(KeyError): ...
class RunStateError(RuntimeError): ...       # resume on a run not awaiting approval / busy

SYSTEM_PROMPT: str   # spec section 5.8
def build_agent(settings: Settings, tools: list[BaseTool], model: BaseChatModel | None = None): ...  # CompiledStateGraph
class Harness:
    def __init__(self, settings: Settings | None = None, model: BaseChatModel | None = None,
                 kb: KnowledgeBase | None = None, backend: MockBackend | None = None): ...
    backend: MockBackend
    def start(self, objective: str) -> RunResult: ...
    def resume(self, run_id: str, approved: bool, comment: str | None = None) -> RunResult: ...
    def get(self, run_id: str) -> RunResult: ...
```

`build_agent` calls `create_agent(model or init_chat_model(settings.model), tools, system_prompt=SYSTEM_PROMPT, context_schema=RunContext, checkpointer=InMemorySaver(), middleware=[...])` with the middleware in this order (the order matters):
1. `IncidentGuardMiddleware()`
2. `HumanInTheLoopMiddleware(interrupt_on={"create_incident": {"allowed_decisions": ["approve", "reject"], "when": needs_approval}})`
3. `ModelCallLimitMiddleware(thread_limit=settings.max_steps, exit_behavior="end")`
4. `ToolCallLimitMiddleware(thread_limit=settings.max_steps * 2, exit_behavior="continue")`
5. `TimeLimitMiddleware()`
6. `MalformedResponseGuard(settings.max_malformed_retries)`
7. `ModelRetryMiddleware(max_retries=2, on_failure="error", initial_delay=settings.retry_initial_delay)`
8. `ToolRetryMiddleware(max_retries=settings.tool_max_retries, retry_on=(TransientToolError,), on_failure="continue", initial_delay=settings.retry_initial_delay)`
9. `TraceMiddleware()`

Trace sits inside both retries so each attempt is recorded.

`Harness`:
- Defaults are `load_settings()`, `MockBackend()` and `default_knowledge_base(settings)`. It builds tools and the agent once, keeps a registry `dict[run_id, _Run(objective, tracer, lock: threading.Lock)]`, and uses `run_id = uuid4().hex` as `thread_id`.
- `start` strips `objective` and raises `ValueError` if it is empty, before any model call.
- Each invoke passes `context=RunContext(run_id, time.monotonic() + settings.max_seconds, tracer)`, so every invoke (start and each resume) gets its own time budget and time spent waiting for approval does not count.
- `resume` raises `RunNotFound` for an unknown id. It raises `RunStateError` if the run is not `awaiting_approval` or its lock is held (`acquire(blocking=False)`). It sends one decision per pending action request: `{"type": "approve"}`, or `{"type": "reject", "message": comment or "User declined to create this incident."}`.
- The model/graph invoke is wrapped in `try/except Exception`: on exception, set the run's `failed` status with `final_answer = f"Run failed: {exc}"`.
- Trace events: `run_started`, `approval_requested` (actions), `approval_decision` (approved, comment), `run_finished` (status).
- Status derivation from `agent.get_state(cfg)`, in order:
  1. Recorded exception → `failed`.
  2. `snapshot.interrupts` → `awaiting_approval`.
  3. `values["harness_status"]` set → that value.
  4. Last message is an `AIMessage` whose content starts with `"Model call limits exceeded"` → `limit_exceeded` (`# ponytail:` relies on the library's message text).
  5. Otherwise `completed`.
- `final_answer` is the last `AIMessage` text when the status is not `awaiting_approval`. `steps = values.get("thread_model_call_count", 0)`. `history` is built from the tracer's `tool_call` events.

`tests/conftest.py` additions:

```python
class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs): return self
def call(name: str, args: dict, id: str = "c1") -> AIMessage    # AIMessage(content="", tool_calls=[...])
def final(text: str = "done") -> AIMessage
def bad_call(id: str = "b1") -> AIMessage                       # invalid_tool_calls=[{"name": "get_service_status", "args": "{oops", "id": id, "error": "bad json", "type": "invalid_tool_call"}]
@pytest.fixture
def make_harness(settings, kb): # (responses: list[AIMessage], **overrides) -> Harness(settings=replace(settings, **overrides), model=ScriptedModel(messages=iter(responses)), kb=kb, backend=MockBackend(slow_seconds=0.5))
```

- [ ] **Step 1: Write failing tests** — one test per line, exact scripts and assertions:

```python
# success
def test_success_completes_with_history_and_trace(make_harness):
    h = make_harness([call("get_service_status", {"service_name": "auth-service"}), final("auth ok")])
    r = h.start("check auth-service")
    assert r.status == "completed" and r.final_answer == "auth ok" and r.steps == 2
    assert [x.tool for x in r.history] == ["get_service_status"] and r.history[0].ok
    types = [json.loads(l)["type"] for l in Path(r.trace_path).read_text().splitlines()]
    assert types[0] == "run_started" and types[-1] == "run_finished" and "tool_call" in types

# tool failures
def test_flaky_tool_is_retried(make_harness):        # call flaky-service, final -> history attempts [1, 2], ok [False, True], status completed
def test_timeout_exhausts_retries_then_continues(make_harness):  # slow-service -> history has 3 attempts (tool_max_retries=2) all ok False; status completed
def test_unknown_service_not_retried(make_harness):  # "nope" -> exactly 1 attempt; final answer reached
def test_unknown_tool_name_returns_error(make_harness):  # call("delete_everything", {}) then final -> completed, no exception
def test_invalid_args_reach_llm_as_error(make_harness):  # create_incident severity "urgent", then final -> status completed (NOT awaiting_approval), backend.incidents == []

# malformed LLM output
def test_malformed_once_recovers(make_harness):      # [bad_call(), final()] -> completed
def test_malformed_repeatedly_fails(make_harness):   # [bad_call("1"), bad_call("2"), bad_call("3"), final()] -> failed
def test_empty_reply_is_retried(make_harness):       # [AIMessage(content=""), final()] -> completed

# approval
INC = {"title": "payment-api degraded", "description": "p99 latency above 2s for 10 minutes", "severity": "high"}
def test_incident_requires_approval(make_harness):   # [call create_incident INC, final] -> start: awaiting_approval, pending_approval[0].args == INC, backend.incidents == []
def test_approve_creates_incident(make_harness):     # then resume(approved=True) -> completed, len(backend.incidents) == 1
def test_reject_skips_and_summarises(make_harness):  # resume(False, "not now") -> completed, incidents == [], final_answer from script
def test_no_second_prompt_after_reject(make_harness):  # [call INC id c1, call INC id c2, final] -> start awaiting; resume(False) -> completed (no second interrupt), incidents == []
def test_two_incidents_one_decision(make_harness):   # one AIMessage with two create_incident tool_calls -> one awaiting with 2 pending; approve -> 2 incidents  (Review Focus 5)
def test_resume_errors(make_harness):                # resume unknown id -> RunNotFound; resume completed run -> RunStateError

# limits
def test_step_limit(make_harness):                   # 20x call(auth-service, ids unique), max_steps=3 -> limit_exceeded, steps == 3
def test_time_limit(make_harness):                   # [call slow-service, final], max_seconds=0.1, tool_max_retries=0 -> limit_exceeded
def test_empty_objective_rejected(make_harness):     # start("   ") -> ValueError  (Review Focus 4)
def test_model_error_marks_failed(make_harness):     # ScriptedModel with an exhausted iterator (responses=[]) -> status failed, final_answer starts with "Run failed"
```

- [ ] **Step 2: Run, expect FAIL** — `pytest tests/test_harness.py -v`.
- [ ] **Step 3: Implement `harness.py`.**
- [ ] **Step 4: Run the full suite, expect PASS** — `pytest -v`. If a test fails because of library behavior, re-check the "Verified library facts" section first, then fix the code (not the assertion) unless the assertion contradicts the spec.
- [ ] **Step 5: Commit** — `feat: harness core with limits, approval and status tracking`

---

### Task 6: CLI + HTTP API

**Files:**
- Create: `agent_harness/cli.py`, `agent_harness/api.py`
- Test: `tests/test_cli.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `Harness`, `RunResult`, `RunNotFound`, `RunStateError` (Task 5).
- Produces:

```python
# cli.py
def main(argv: list[str] | None = None, harness: Harness | None = None, input_fn: Callable[[str], str] = input) -> int: ...
# api.py
class RunRequest(BaseModel):      objective: str = Field(min_length=1, max_length=4000)   # also reject whitespace-only (validator) -> 422
class ApprovalRequest(BaseModel): approved: bool; comment: str | None = None
def create_app(harness: Harness | None = None) -> FastAPI: ...
```

CLI:
- `python -m agent_harness.cli "<objective>"`.
- When no harness is injected and `OPENAI_API_KEY` is unset, print `Error: OPENAI_API_KEY is not set (see .env.example)` to stderr and return 2.
- Configure `logging.basicConfig(level=INFO, format="%(message)s")`.
- Loop while `awaiting_approval`: print each pending action's title, severity and description, then ask `input_fn("Approve? [y/N] ")`. On anything but `y`/`yes`, ask `input_fn("Reason (optional): ")`. Then call `resume`.
- At the end, print the final answer, `status`, `run_id` and `trace_path`.
- Return 0 when `completed`, 1 otherwise. An empty objective prints an error and returns 1.

API:
- `POST /runs` → `harness.start` → `RunResult`.
- `POST /runs/{run_id}/approval` → `resume`; `RunNotFound` → 404, `RunStateError` → 409.
- `GET /runs/{run_id}` → `get`; 404 when unknown.
- The harness is built lazily inside `create_app` when not injected, with the same `OPENAI_API_KEY` check (print the same message to stderr and `raise SystemExit(2)`).
- Run with `uvicorn --factory agent_harness.api:create_app`. Do not create the app at module level.

- [ ] **Step 1: Write failing tests**

```python
# test_cli.py
def test_cli_approve_flow(make_harness, capsys):     # script [call create_incident INC, final("created")]; input_fn answers "y" -> returns 0, stdout contains "created" and "completed"
def test_cli_reject_flow(make_harness):              # answers "n", "not needed" -> returns 0, backend.incidents == []
def test_cli_missing_key(monkeypatch, capsys):       # delenv OPENAI_API_KEY, main(["x"]) -> 2, stderr contains "OPENAI_API_KEY"   (Review Focus 1)

# test_api.py
def test_api_approval_roundtrip(make_harness):       # TestClient(create_app(h)): POST /runs -> 200 status awaiting_approval; POST approval {"approved": true} -> completed; GET -> completed
def test_api_404_and_409(make_harness):              # GET /runs/nope -> 404; approval on completed run -> 409   (Review Focus 3)
def test_api_rejects_blank_objective(make_harness):  # POST /runs {"objective": "   "} -> 422   (Review Focus 4)
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement `cli.py` (with `if __name__ == "__main__": sys.exit(main())`) and `api.py`.**
- [ ] **Step 4: Run, expect PASS** — `pytest -v`.
- [ ] **Step 5: Commit** — `feat: CLI and HTTP API`

---

### Task 7: README + live smoke test

**Files:**
- Create: `README.md`, `tests/test_live.py`

- [ ] **Step 1: Write `tests/test_live.py`** — `pytestmark = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")`. Build `Harness(kb=KnowledgeBase(QdrantClient(":memory:"), openai_embedder(settings.embedding_model)))` and `start("What is the current status of auth-service?")`. Assert `status == "completed"`, `"get_service_status" in [h.tool for h in r.history]`, and that `final_answer` is non-empty.

- [ ] **Step 2: Run** — `pytest -v` → every test passes, the live test is SKIPPED without a key.

- [ ] **Step 3: Write `README.md`** (English, short):
  1. What it is (2 lines).
  2. Setup: `pip install -e ".[dev]"`, `cp .env.example .env`, add the key.
  3. Start Qdrant: `docker run -p 6333:6333 qdrant/qdrant`.
  4. CLI example.
  5. API: `uvicorn --factory agent_harness.api:create_app`, plus three `curl` examples (start, approve, get).
  6. Tests: `pytest`.
  7. A table mapping each requirement to its file/middleware.
  8. Demo services (`flaky-service`, `slow-service`, `corrupt-service`).
  9. Known limits: in-memory runs, a single process, a timed-out tool thread keeps running.

- [ ] **Step 4: Manual check of the commands in the README** — run `pytest` and `python -m agent_harness.cli --help`. Expected: tests pass, help prints.

- [ ] **Step 5: Commit** — `docs: README and live smoke test`
