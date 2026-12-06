# Ops Agent Harness

An agent harness for an operations assistant. It runs an LLM ↔ tool loop on LangChain's `create_agent` (built on LangGraph). It validates tool inputs and outputs, retries transient failures, enforces step and time limits, and asks a human before calling `create_incident`. Every run is traced to a JSONL file.

| Submission | Link |
|---|---|
| Code | https://github.com/eav-solution/agent-harness |
| Documentation (slides) | https://canva.link/u94v7cqzm5g2ne3 (source: [`agent-harness-report.pptx`](https://github.com/eav-solution/agent-harness/blob/main/agent-harness-report.pptx)) |
| Postman collection | [`postman/agent-harness.postman_collection.json`](https://github.com/eav-solution/agent-harness/blob/main/postman/agent-harness.postman_collection.json) |
| Mock dataset (HuggingFace) | https://huggingface.co/datasets/eav-solution/agent-harness-runbooks |

## Setup

**Docker Compose** (API + Qdrant, API on `localhost:8000`, reachable from this machine only):

```bash
cp .env.example .env          # then set OPENAI_API_KEY
docker compose up -d --build
```

CLI inside the container (the approval prompt is interactive):

```bash
docker compose run --rm agent-harness python -m agent_harness.cli "Check payment-api and open an incident if it is degraded"
```

Postman collection: see [Test](#test).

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

Postman (16 requests in 4 folders: approve, reject, tool failures, 4xx; run the folders in order, `runId` is saved automatically):

```bash
npx newman run postman/agent-harness.postman_collection.json --timeout-request 120000
```

## Code tour (for reviewers)

About 800 lines in `agent_harness/`. Read these, in this order:

| Requirement | Code | Test |
|---|---|---|
| Agent loop + safety middleware, in order | [`build_agent`](agent_harness/harness.py#L94) | `tests/test_harness.py` |
| State, history, final status | [`Harness.start / resume`](agent_harness/harness.py#L137), [`_result`](agent_harness/harness.py#L187) | `test_success_*`, `test_resume_errors` |
| Tool input / output validation | [schemas](agent_harness/tools.py#L29), [`guarded`](agent_harness/tools.py#L111) | `tests/test_tools.py` |
| Tool errors, timeouts, retries | [`guarded`](agent_harness/tools.py#L111) + `ToolRetryMiddleware` in `build_agent` | `test_transient_*`, `test_timeout_*`, `test_permanent_*` |
| Malformed LLM replies | [`MalformedResponseGuard`](agent_harness/middleware.py#L83) | `test_malformed_*` |
| Step / time limits | `ModelCallLimitMiddleware`, [`TimeLimitMiddleware`](agent_harness/middleware.py#L64) | `test_step_limit`, `test_time_limit` |
| Approval before `create_incident` | HITL in `build_agent`, [`needs_approval`](agent_harness/middleware.py#L44), [`IncidentGuardMiddleware`](agent_harness/middleware.py#L113) | `test_incident_*`, `test_approve_*`, `test_reject_*` |
| Logs / traces | [`TraceMiddleware`](agent_harness/middleware.py#L131), [`Tracer`](agent_harness/tracing.py) | `test_success_*` |
| Objective via API / CLI | [`api.py`](agent_harness/api.py), [`cli.py`](agent_harness/cli.py) | `tests/test_api.py`, `tests/test_cli.py` |

## Knowledge base

Knowledge base documents (runbooks) are plain files in [`knowledge_base/`](knowledge_base/): one `*.md` per document, first line `# Title`, the rest is the content. They are indexed into Qdrant at startup and re-indexed when a file is added, removed or edited. With Docker Compose, edit a file then run `docker compose restart agent-harness`.

Mock dataset: 6 ops runbooks written for the demo services, plus 28 security incident-response runbooks (`hf-*.md`) imported from the public HuggingFace dataset [AriaAICompany/incident-rag-runbooks](https://huggingface.co/datasets/AriaAICompany/incident-rag-runbooks) (CC-BY-4.0, synthetic; English, current versions only). Re-import the pinned revision with `python scripts/fetch_hf_knowledge_base.py`.

The whole knowledge base is published as [eav-solution/agent-harness-runbooks](https://huggingface.co/datasets/eav-solution/agent-harness-runbooks). To publish a new version:

```bash
uv run python scripts/export_hf_dataset.py
uvx --from huggingface_hub hf upload eav-solution/agent-harness-runbooks dist/hf-dataset . --repo-type dataset
```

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
