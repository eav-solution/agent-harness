# Agent Harness for an Operations Assistant — Design

Date: 2026-12-05

> Historical design record. Names may have changed since (for example the knowledge base now lives in `knowledge_base/*.md` and Docker Compose was added); see `README.md` and `docs/REPORT.md` for the current state.

## 1. Purpose

An assessment of agent-harness design skills: LLM ↔ tool loop, state, error handling, safety controls, observability, tests. Reviewers read the code, run the tests and may run the CLI/API with their own key.

Priority: every grading criterion maps visibly to one specific place in the code. Simple, no over-complication.

## 2. Goals / non-goals / anti-goals

**Goals** (from the brief + output requirements):
- Accept an objective via **both CLI and HTTP API**.
- LLM ↔ tool loop calling a **real LLM**.
- Validate tool input and output.
- Keep state and execution history.
- Handle tool errors, timeouts, retries and malformed LLM output.
- Prevent infinite loops with step and time limits.
- Require user approval before `create_incident`.
- Log/trace every run.
- 3 mock tools.
- Tests: success, tool failure, approval, execution limits.
- Short, clear README: how to run and test.

**Non-goals:** keeping runs across server restarts, API auth, multiple users, streaming, UI, Docker image optimisation (added later on request: `docker-compose.yml` running the API + Qdrant), integration with a real incident system.

**Anti-goals** (counts as broken even if it runs):
- Over-engineering: needless abstractions, extra files or layers.
- Tests that call the network or need an API key.
- Any path that calls `create_incident` without approval.
- Using a deprecated API (`create_react_agent`).

## 3. Constraints (agreed with the user)

- Python.
- **`langchain.agents.create_agent`** (prebuilt agent on LangGraph, LangChain v1+) + middleware. No `create_react_agent` (deprecated since LangGraph v1).
- LLM: OpenAI via `init_chat_model`, default model `openai:gpt-6-luna` (ID `gpt-6-luna` checked against OpenAI docs). Key + model in `.env` (with `.env.example`). The user adds the key.
- Rejected approval → tell the LLM it was rejected, the LLM writes the final answer itself; **never ask again for `create_incident` approval in the same run**.

## 4. Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| A. Prebuilt agent + middleware (`create_agent`) | Little code; built-in middleware covers approval / limits / retry; small custom middleware for the gaps | **Chosen by the user** |
| B. Hand-built `StateGraph` (agent → guard → approval → tools) | Full control, loop is explicit; more code | Not chosen |
| C. Hand-written loop without LangGraph | Violates the LangGraph constraint | Rejected |

The user first picked `create_react_agent`; recon found it deprecated and the user agreed to switch to `create_agent`.

## 5. Design

### 5.1 File layout

```
agent_harness/
  __init__.py
  config.py       # reads .env: model, limits
  tools.py        # 3 mock tools, Pydantic input/output schemas, timeout wrapper, custom errors
  middleware.py   # custom middleware: time limit, malformed guard, rejection guard, trace
  harness.py      # build_agent(model=None), Harness.start / resume / get
  cli.py          # python -m agent_harness.cli "objective"
  api.py          # FastAPI app
tests/
  conftest.py     # scripted fake chat model, harness fixture
  test_tools.py
  test_harness.py
  test_api.py
.env.example
pyproject.toml
README.md
```

Dependencies: `langchain` (>=1.x), `langchain-openai`, `langgraph`, `qdrant-client`, `fastapi`, `uvicorn`, `pydantic`, `python-dotenv`. Dev: `pytest`, `httpx` (TestClient).

### 5.2 Core: `Harness`

The CLI and API are thin shells over the same core:

- `start(objective) -> RunResult`: create a `run_id` (uuid), use it as `thread_id`, invoke the agent until it finishes or is interrupted.
- `resume(run_id, approved: bool, comment: str | None) -> RunResult`: map to `Command(resume={"decisions": [...]})` and invoke again.
- `get(run_id) -> RunResult`: read the current state.

`RunResult`: `run_id`, `status`, `final_answer`, `pending_approval` (pending `create_incident` tool calls: name + args), `history` (tool calls: name, args, result/error, attempt number, latency), `steps` (number of model calls), `trace_path`.

**Status:** `running` | `awaiting_approval` | `completed` | `failed` | `limit_exceeded`.

State: messages in the checkpoint (`MemorySaver`, in-memory) + a `dict[run_id → metadata]` registry (objective, status, start time). A restart loses pending runs — accepted (a ponytail comment names the upgrade path: `SqliteSaver`).

`build_agent` takes an optional `model` so tests can inject a fake model; default is `init_chat_model(settings.model)`.

### 5.3 Middleware (order matters)

Built-in:
- `HumanInTheLoopMiddleware(interrupt_on={"create_incident": {"allowed_decisions": ["approve", "reject"]}})`. No `edit` (keep it simple). Batched mode: one user decision applies to every pending `create_incident` in that turn.
- `ModelCallLimitMiddleware(thread_limit=MAX_STEPS, exit_behavior="end")` — counts across resumes (thread = run).
- `ToolCallLimitMiddleware` — total tool calls per run (e.g. `MAX_STEPS * 2`) as a safety net.
- `ToolRetryMiddleware(max_retries=TOOL_MAX_RETRIES, retry_on=(ToolTimeoutError, TransientToolError), on_failure="continue")` — retries transient errors only; validation errors are not retried. When retries run out → error ToolMessage to the LLM.
- `ModelRetryMiddleware` — retries LLM API call failures.

Custom (each small):
- **TimeLimit**: before each model call, if elapsed time exceeds `MAX_SECONDS` → end the run with status `limit_exceeded`. Time spent waiting for approval **does not count** (measured per invoke: start and each resume get their own budget).
- **MalformedResponseGuard**: after each model call, if the AIMessage has `invalid_tool_calls` (broken JSON args) or is completely empty (no text, no tool call) → add an error feedback message and go back to the model; more than `MAX_MALFORMED_RETRIES` (default 2) in a row → status `failed`. Unknown tool / args failing the schema: `create_agent`'s tool node already returns the error to the model — the builder confirms this behaviour and tests it.
- **PreApprovalGuard**: runs **before** the HITL interrupt, for every `create_incident` the model requests:
  - args failing the schema (e.g. `severity="urgent"`) → return a validation-error ToolMessage to the LLM, **without** asking the approver (never make a human approve a call that is certain to fail);
  - a `create_incident` was already rejected in this run → return the ToolMessage "blocked: user rejected incident creation earlier in this run", without asking again.
  Calls handled by the guard never reach HITL. The order relative to HITL must be fixed and tested.
- **Trace**: write JSONL to `traces/<run_id>.jsonl` + a compact console log (stdlib `logging`). Events: `run_started`, `model_call` (latency, requested tool calls, token usage if available), `tool_call` (every attempt: args, result/error, latency, attempt), `approval_requested`, `approval_decision`, `limit_hit`, `malformed_response`, `run_finished` (status). Placed **inside** ToolRetry so every attempt is recorded.

The harness derives the final status from state (e.g. a limit middleware fired, the guard's failed flag) — the builder picks how to read it.

### 5.4 Mock tools (`tools.py`)

Each tool: Pydantic `args_schema` for input, a Pydantic model for output (a wrapper validates output; invalid → `ToolOutputError`, not retried). Timeout: the wrapper runs the tool in a `ThreadPoolExecutor`, `future.result(timeout=TOOL_TIMEOUT_SECONDS)` → `ToolTimeoutError` (ponytail comment: the abandoned thread keeps running, accepted for mocks).

- `search_knowledge_base(query)`: `query` 1–200 characters. **Vector search on a local Qdrant** (requested by the user).
  - Data: 4–5 sample runbooks (payment-api, database failover, severity guide, on-call escalation…), seeded on the first tool call if the collection does not exist (lazy — the other tools still work if Qdrant is not running).
  - Real embeddings: OpenAI `text-embedding-3-small` (same key). The embedding function is injected; tests use a deterministic fake embedding, no network.
  - Returns at most 3 results `{title, snippet, score}`, filtered by a score threshold (below threshold → empty).
  - Qdrant/embedding errors (connection, timeout) → `TransientToolError` (retried).
  - Qdrant mode: **server run with Docker** (agreed with the user), `QdrantClient(url=QDRANT_URL)`, default `http://localhost:6333`. README explains `docker run -p 6333:6333 qdrant/qdrant`. Tests use `QdrantClient(":memory:")` — no Docker needed to run tests.
- `get_service_status(service_name)`: `service_name` regex `^[a-z0-9-]{1,50}$`. Data:
  - `payment-api`: degraded · `auth-service`: operational · `search-service`: down
  - `flaky-service`: the first call of each run raises `TransientToolError`, then succeeds → retry demo
  - `slow-service`: sleeps longer than the timeout → timeout demo
  - `corrupt-service`: returns a payload that fails the schema → output validation demo
  - any other name → `ToolInputError("unknown service")`, returned to the LLM, not retried
  - Output: `{service_name, status: operational|degraded|down, details, checked_at}`.
- `create_incident(title, description, severity)`: `title` 5–120, `description` 10–2000, `severity` ∈ `low|medium|high|critical`. Stored in an in-memory list, returns `{incident_id: "INC-xxxx", status: "created", ...}`.

The "first call" state of `flaky-service` must be resettable in tests.

### 5.5 Config (`.env`)

```
OPENAI_API_KEY=
MODEL=openai:gpt-6-luna
MAX_STEPS=10
MAX_SECONDS=60
TOOL_TIMEOUT_SECONDS=5
TOOL_MAX_RETRIES=2
EMBEDDING_MODEL=text-embedding-3-small
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=runbooks
```

`python-dotenv` + `os.getenv` with defaults. No pydantic-settings.

### 5.6 CLI

`python -m agent_harness.cli "Check payment-api and open an incident if it is degraded"`

Prints each step compactly (which tool, short result). On an interrupt: prints title / description / severity, asks `Approve? [y/N]`, and on N asks for an optional reason. At the end: the answer, status, run_id, trace path. Exit code 0 if `completed`, non-zero otherwise.

### 5.7 HTTP API (FastAPI)

- `POST /runs` body `{objective}` → `RunResult` (`completed` or `awaiting_approval` …).
- `POST /runs/{run_id}/approval` body `{approved: bool, comment?: str}` → `RunResult`. 404 if the run does not exist, 409 if the run is not `awaiting_approval`.
- `GET /runs/{run_id}` → `RunResult`.
- Body validation errors: FastAPI's default 422.

Sync endpoints (FastAPI runs them in a threadpool). One process.

### 5.8 System prompt

Short: an operations assistant; use tools to look up status / runbooks before concluding; only propose `create_incident` with evidence of an incident and when it fits the objective; pick severity from the severity guide; if rejected, do not retry, summarise the situation.

### 5.9 Tests (pytest, no network)

A scripted fake chat model in `conftest.py` (returns predefined AIMessages in order; supports `bind_tools`). Each test resets the mock data.

Minimum:
1. **Success**: call `get_service_status("auth-service")` then answer → `completed`, history has the tool call, the trace file has `run_started` … `run_finished`.
2. **Tool failure**: `flaky-service` retries then succeeds (history has 2 attempts); `slow-service` times out on every retry → error ToolMessage, run still `completed`; unknown service → validation error to the LLM, no retry; `corrupt-service` → output validation error.
3. **Input validation**: `create_incident` with severity `"urgent"` → error to the LLM, **no interrupt**, tool does not run; `get_service_status` with a name failing the regex → error to the LLM.
3b. **Knowledge base**: Qdrant `:memory:` + fake embedding → a query matching a runbook returns the right document; an unrelated query → empty.
4. **Malformed LLM output**: `invalid_tool_calls` once → recovers to `completed`; repeatedly → `failed`.
5. **Approval**: approve → incident created; reject → no incident, a final answer exists; after a reject the model calls `create_incident` again → blocked, no second interrupt.
6. **Limits**: model calls tools forever → `limit_exceeded` at `MAX_STEPS`; small `MAX_SECONDS` + slow step → `limit_exceeded`.
7. **API**: `POST /runs` → `awaiting_approval` → `POST /approval` → `completed`; 404 / 409.
8. **Live smoke test** (optional): calls the real LLM, skips itself without `OPENAI_API_KEY`.

### 5.10 README

English, short: install (`pip install -e ".[dev]"`), create `.env`, run the CLI, run the API (with `curl` examples), run the tests, a short map from requirement → place in the code.

## 6. Left to the builder

- How to read state to derive the final status (limit / failed).
- How to implement each custom middleware with the LangChain v1 middleware API (hooks `before_model` / `after_model` / `wrap_tool_call`, `jump_to`).
- The exact middleware order, as long as the constraints in 5.3 hold.
- Fake model details, sample runbook content, console log format.

## 7. Decisions made by Claude — not separately confirmed by the user

- Python; FastAPI; in-memory `MemorySaver`.
- Approve/reject only, no edit; one decision applies to every pending call in the turn.
- Time waiting for approval does not count toward `MAX_SECONDS`.
- Default limit values in 5.5.
- Special mock services (`flaky`, `slow`, `corrupt`).
- JSONL traces in `traces/`.
- README in English.
- Live smoke test skips itself.
- Validate `create_incident` args before asking for approval (from the builder check).
- OpenAI `text-embedding-3-small` embeddings; lazy runbook seeding; score threshold.
- Only `docker run` in the README, no docker-compose (later superseded: docker-compose was added on request).
