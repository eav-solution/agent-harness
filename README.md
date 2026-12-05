# Ops Agent Harness

An agent harness for an operations assistant. It runs an LLM ↔ tool loop on LangChain's `create_agent` (built on LangGraph). It validates tool inputs and outputs, retries transient failures, enforces step and time limits, and asks a human before calling `create_incident`. Every run is traced to a JSONL file.

## Setup

**Docker Compose** (API + Qdrant, API on `localhost:8000`):

```bash
cp .env.example .env          # then set OPENAI_API_KEY
docker compose up -d --build
```

CLI inside the container (the approval prompt is interactive):

```bash
docker compose run --rm agent-harness python -m agent_harness.cli "Check payment-api and open an incident if it is degraded"
```

Test commands and the Postman collection: [`docs/REPORT.md`](docs/REPORT.md).

**Local** (for development and `pytest`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # then set OPENAI_API_KEY
docker run -d -p 6333:6333 qdrant/qdrant   # vector store for search_knowledge_base
```

The model is configured in `.env` (`MODEL=openai:gpt-6-luna`), along with the limits.

## Run locally

**CLI**

```bash
python -m agent_harness.cli "Check payment-api and open an incident if it is degraded"
```

When the agent wants to create an incident, the CLI shows it and asks `Approve? [y/N]`.

**HTTP API**

```bash
uvicorn --factory agent_harness.api:create_app
```

```bash
# start a run -> returns run_id and status (completed / awaiting_approval / failed / limit_exceeded)
curl -s localhost:8000/runs -H 'content-type: application/json' \
  -d '{"objective": "Check payment-api and open an incident if it is degraded"}'

# approve or reject a pending create_incident
curl -s localhost:8000/runs/<run_id>/approval -H 'content-type: application/json' \
  -d '{"approved": true}'

# state, tool-call history, final answer, trace path
curl -s localhost:8000/runs/<run_id>
```

## Test

```bash
pytest
```

The tests use a scripted fake LLM and in-memory Qdrant, so they need no API key, Docker or network. `tests/test_live.py` calls the real LLM and is skipped unless `OPENAI_API_KEY` is set.

## Where each requirement lives

| Requirement | Where |
|---|---|
| Objective via CLI / API | `cli.py`, `api.py` → `Harness.start / resume / get` (`harness.py`) |
| LLM ↔ tool loop | `create_agent` in `harness.build_agent` |
| Tool input/output validation | Pydantic `args_schema` + `guarded()` output check (`tools.py`) |
| State + history | LangGraph checkpointer (per-run thread) + `RunResult.history` |
| Tool errors, timeouts, retries | `guarded()` timeout, `ToolRetryMiddleware` (transient errors only), `ModelRetryMiddleware` |
| Malformed LLM responses | `MalformedResponseGuard` (`middleware.py`) |
| Step / time limits | `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, `TimeLimitMiddleware` |
| Approval before `create_incident` | `HumanInTheLoopMiddleware` + `IncidentGuardMiddleware` (no re-ask after a reject) |
| Logs / traces | `TraceMiddleware` + `Tracer` → `traces/<run_id>.jsonl` and console |

## Demo services

`get_service_status` knows about these services:
- `payment-api` (degraded)
- `auth-service` (operational)
- `search-service` (down)
- `flaky-service`: fails every other call, which shows a retry
- `slow-service`: exceeds the timeout
- `corrupt-service`: returns invalid output

## Known limits

- Runs are kept in memory, in a single process. A server restart loses runs that are waiting for approval.
- A timed-out mock tool's thread keeps running in the background.
