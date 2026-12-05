# Ops Agent Harness — Report

An operations assistant: it takes an objective, loops LLM ↔ tools until it can answer, and **asks a human before opening an incident**. CLI + HTTP API, every run traced to JSONL.

| Submission | Link |
|---|---|
| Code | https://github.com/eav-solution/agent-harness |
| Documentation | [`docs/REPORT.md`](https://github.com/eav-solution/agent-harness/blob/main/docs/REPORT.md) |
| Postman collection | [`docs/postman/agent-harness.postman_collection.json`](https://github.com/eav-solution/agent-harness/blob/main/docs/postman/agent-harness.postman_collection.json) |
| Mock dataset (HuggingFace) | https://huggingface.co/datasets/eav-solution/agent-harness-runbooks |

| Tool | Kind |
|---|---|
| `get_service_status` | read-only mock (`operational` / `degraded` / `down`) |
| `search_knowledge_base` | read-only; mock data (34 runbooks) but a real vector search: Qdrant + OpenAI embeddings (tests use a fake embedding and in-memory Qdrant) |
| `create_incident` | side effect (mock), **needs approval** |

## 1. Run with Docker Compose

```bash
cp .env.example .env        # set OPENAI_API_KEY
docker compose up -d --build
```

API on `http://localhost:8000` (Swagger at `/docs`). Qdrant is internal to the compose network. Traces are written to `./traces`.

```bash
docker compose logs -f agent-harness   # live logs
docker compose down                    # stop (add -v to drop Qdrant data)
```

## 2. Test

**Unit tests** (local, no key / network / Docker — scripted fake LLM, in-memory Qdrant; 60 tests, ~12 s):

```bash
pip install -e ".[dev]" && pytest
```

**API smoke test** against the compose stack:

```bash
# 1. start a run -> awaiting_approval (payment-api is degraded)
ID=$(curl -s localhost:8000/runs -H 'content-type: application/json' \
  -d '{"objective":"Check payment-api and open an incident if it is degraded"}' | jq -r .run_id)

# 2. approve (or {"approved":false,"comment":"..."} to reject) -> completed
curl -s localhost:8000/runs/$ID/approval -H 'content-type: application/json' -d '{"approved":true}' | jq '.status, .final_answer'

# 3. state + tool history
curl -s localhost:8000/runs/$ID | jq '.status, [.history[].tool]'
```

**CLI** inside the container (asks `Approve? [y/N]` when needed):

```bash
docker compose exec agent-harness python -m agent_harness.cli "Check payment-api and open an incident if it is degraded"
```

**Knowledge base** (HuggingFace runbooks): edit or add `knowledge_base/*.md`, restart to re-index, then ask:

```bash
docker compose restart agent-harness
curl -s localhost:8000/runs -H 'content-type: application/json' \
  -d '{"objective":"A user reported a phishing email. What evidence should we collect first and who owns it? Do not open an incident."}' | jq '.status, [.history[].tool], .final_answer'
```

**Postman / Newman** — import [`postman/agent-harness.postman_collection.json`](postman/agent-harness.postman_collection.json), or:

```bash
npx newman run docs/postman/agent-harness.postman_collection.json --timeout-request 120000
```

16 requests in 4 folders: approve path, reject path, error handling (`flaky-service` retry, `slow-service` timeout, `corrupt-service` bad output, unknown service), and `422` / `404` / `409`. Variables: `baseUrl` (default `http://localhost:8000`), `runId` (saved automatically). Run folders in order. Tests check status and tool history, not answer text (LLM wording varies).

## 3. Approach

```mermaid
flowchart LR
    CLI[CLI] --> H[Harness<br/>start / resume / get]
    API[FastAPI] --> H
    H --> A[create_agent + middleware]
    A --> LLM[(OpenAI)]
    A --> T[3 tools] --> Q[(Qdrant)]
    A --> CP[(checkpointer)]
    A --> TR[(traces/*.jsonl)]
```

Rule: **reuse the framework, write only what it lacks.** LangChain v1 `create_agent` gives the loop, checkpoints, human-in-the-loop, call limits and retries. Four small custom middlewares add the rest. ~920 lines of Python.

| Concern | How |
|---|---|
| Tool input / output validation | Pydantic `args_schema`; `guarded()` validates output |
| Timeout / retry | Per-tool thread timeout; retries only on transient errors of read-only tools; `create_incident` never retried |
| Malformed LLM reply | Re-ask up to 2×, then `failed` |
| Infinite loop | `MAX_STEPS` model calls, `2×MAX_STEPS` tool calls, `MAX_SECONDS` wall clock |
| Approval | `HumanInTheLoopMiddleware` on `create_incident`; no re-ask after a reject |
| Tracing | Every model call (latency, tokens) and tool attempt → JSONL + console |

**Stack:** Python 3.11+ (image 3.13-slim) · LangChain `create_agent` on LangGraph · OpenAI chat + `text-embedding-3-small` · Qdrant · FastAPI + Uvicorn · Pydantic v2 · pytest · Docker Compose.

**Data design** (no relational DB yet):

| Store | Content |
|---|---|
| `knowledge_base/*.md` | Source of truth: one document per file, first line `# Title`, rest = content. 34 docs: 6 ops runbooks for the demo services + 28 security runbooks (`hf-*.md`) from the public HuggingFace dataset [AriaAICompany/incident-rag-runbooks](https://huggingface.co/datasets/AriaAICompany/incident-rag-runbooks) (CC-BY-4.0, synthetic), imported by `scripts/fetch_hf_knowledge_base.py` at a pinned revision. Published as [eav-solution/agent-harness-runbooks](https://huggingface.co/datasets/eav-solution/agent-harness-runbooks) |
| Qdrant `knowledge_base` | Index of those files: vector 1536-d cosine of `"title. content"`; payload `{title, content}`; top 3, score ≥ 0.3, snippet up to 1500 chars (whole runbook). Re-indexed on startup when a file was added, removed or edited |
| LangGraph `InMemorySaver` | Per run (`thread_id = run_id`): messages, call counters, `harness_status`, pending approval |
| `traces/<run_id>.jsonl` | Events: `run_started`, `model_call`, `tool_call`, `malformed_response`, `limit_hit`, `approval_requested`, `approval_decision`, `run_finished` — each with `ts`, `run_id` |

## 4. API

| Method | Path | Body | Codes |
|---|---|---|---|
| `POST` | `/runs` | `{"objective": "..."}` (1–4000 chars) | 200, 422 |
| `POST` | `/runs/{run_id}/approval` | `{"approved": bool, "comment"?: "..."}` | 200, 404, 409, 422 |
| `GET` | `/runs/{run_id}` | — | 200, 404 |

All return `RunResult`: `run_id, objective, status, final_answer, pending_approval[], history[], steps, trace_path`. Status: `completed`, `awaiting_approval`, `failed`, `limit_exceeded`, `running`.

## 5. Environment variables (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — **required** | Chat model + embeddings |
| `MODEL` | `openai:gpt-6-luna` | `provider:model` for `init_chat_model` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Runbook embeddings |
| `MAX_STEPS` | `10` | Max model calls per run |
| `MAX_SECONDS` | `60` | Time budget per start / resume |
| `TOOL_TIMEOUT_SECONDS` | `5` | Per tool call |
| `TOOL_MAX_RETRIES` | `2` | Retries for transient tool errors |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint (compose sets `http://qdrant:6333`) |
| `QDRANT_COLLECTION` | `knowledge_base` | Qdrant collection |
| `KNOWLEDGE_BASE_DIR` | `knowledge_base` | Folder of `*.md` documents (compose mounts `./knowledge_base`) |
| `TRACE_DIR` | `traces` | Folder for `<run_id>.jsonl` traces (compose sets `/app/traces`, mounted to `./traces`) |
| `API_PORT` | `8000` | Host port (compose) |

## 6. Limitations

- Runs live in memory: a restart loses them (including pending approvals); one process only, no horizontal scaling; memory grows with every run.
- No auth or rate limit: anyone reaching the API can start runs and approve incidents; no approver identity, approvals never expire.
- `POST /runs` blocks until the run ends or pauses; no streaming, no cancel, no list of runs.
- `get_service_status` and `create_incident` are in-memory mocks; `search_knowledge_base` needs a running Qdrant and an OpenAI key for embeddings. A timed-out tool thread keeps running in the background.
- Time limit checked before each model call, so a run can overshoot by one step. One decision covers several parallel `create_incident` calls.
- Knowledge base: short local `.md` files, one vector per file (no chunking, so long documents would be cut at 1500 chars); a change is picked up only on restart; embeddings tied to OpenAI.
- The HuggingFace runbooks are synthetic security playbooks (phishing, ransomware, account takeover, data leak, cloud exposure), not real procedures; their content reaches the LLM as tool output, so only import datasets you have reviewed.
- Traces are plain local files: no rotation, no redaction. No health endpoint or metrics.

## 7. Future improvements

1. **Durable state:** Postgres — LangGraph `PostgresSaver` plus tables `runs`, `approvals` (who / when / decision / expiry), `run_events` (replaces JSONL). Survives restarts, scales out.
2. **Auth + RBAC:** API key / OIDC, `approver` role for `/approval`, rate limit and token budget per user.
3. **Async runs:** `202 Accepted` + worker queue, `GET /runs`, cancel, SSE streaming, Slack / webhook when approval is needed.
4. **Real integrations:** Prometheus / Datadog for status, PagerDuty / Jira for incidents with idempotency keys; async I/O so timeouts truly cancel.
5. **Observability:** OpenTelemetry / LangSmith, Prometheus metrics (status, latency, tokens, cost), `/healthz`, log redaction.
6. **Knowledge base ingestion:** runbooks from Confluence / Git, chunking for long documents, re-index on file change, hybrid search.
7. **Evaluation:** scenario set scored by an LLM judge in CI (right tool, right severity, no needless incidents).
