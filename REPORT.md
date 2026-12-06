# Ops Agent Harness — Report

An operations assistant: it takes an objective, loops LLM ↔ tools until it can answer, and **asks a human before opening an incident**. CLI + HTTP API, every run traced.

| Submission | Link |
|---|---|
| Code | https://github.com/eav-solution/agent-harness |
| Postman collection | [`docs/postman/agent-harness.postman_collection.json`](postman/agent-harness.postman_collection.json) |
| Mock dataset | https://huggingface.co/datasets/eav-solution/agent-harness-runbooks |

## 1. Approach

```mermaid
flowchart LR
    CLI --> H[Harness<br/>start / resume / get]
    API[FastAPI] --> H
    H --> A[create_agent + middleware]
    A --> LLM[(OpenAI)]
    A --> T[3 tools] --> Q[(Qdrant)]
    A --> TR[(traces/*.jsonl)]
```

Reuse the framework, write only what it lacks: LangChain v1 `create_agent` gives the loop, checkpoints, human-in-the-loop, call limits and retries; four small custom middlewares add the rest (~770 lines of Python).

| Concern | How |
|---|---|
| Validation | Pydantic schemas for tool input and output |
| Errors | Per-tool timeout; retry only transient errors of read-only tools; `create_incident` never retried |
| Malformed LLM reply | Re-ask up to 2×, then `failed` |
| Loop limits | `MAX_STEPS` model calls, `2×MAX_STEPS` tool calls, `MAX_SECONDS` per invoke |
| Approval | Run pauses before `create_incident`; no re-ask after a reject |
| Tracing | Each model call (latency, tokens) and tool attempt → JSONL + console |

**Tools:** `get_service_status` and `create_incident` are in-memory mocks; `search_knowledge_base` is a real vector search (Qdrant + OpenAI embeddings) over mock data.

**Stack:** Python 3.11+ · LangChain `create_agent` / LangGraph · OpenAI · Qdrant · FastAPI · Pydantic v2 · pytest · Docker Compose.

**Data design** (no relational DB):

| Store | Content |
|---|---|
| `knowledge_base/*.md` | 34 runbooks, one per file (`# Title` + body): 6 ops runbooks + 28 from [AriaAICompany/incident-rag-runbooks](https://huggingface.co/datasets/AriaAICompany/incident-rag-runbooks) (CC-BY-4.0, synthetic) |
| Qdrant `knowledge_base` | One 1536-d cosine vector per file, payload `{doc_id, title, content}`; top 3, score ≥ 0.3; re-indexed at startup when files change |
| LangGraph checkpointer | Per run (`thread_id = run_id`): messages, counters, pending approval |
| `traces/<run_id>.jsonl` | `run_started`, `model_call`, `tool_call`, `approval_*`, `limit_hit`, `malformed_response`, `run_finished` |

## 2. API and Postman

| Method | Path | Body | Codes |
|---|---|---|---|
| `POST` | `/runs` | `{"objective": "..."}` | 200, 422 |
| `POST` | `/runs/{run_id}/approval` | `{"approved": bool, "comment"?: "..."}` | 200, 404, 409, 422 |
| `GET` | `/runs/{run_id}` | — | 200, 404 |

Response: `run_id, status, final_answer, pending_approval[], history[], steps, trace_path`. Status: `completed`, `awaiting_approval`, `failed`, `limit_exceeded`, `running`.

Postman: 16 requests in 4 folders (approve, reject, tool failures, 4xx). Run folders in order; `runId` is saved automatically. Checks status and tool history, not answer text. Last run: 41/41 assertions passed.

```bash
docker compose up -d --build     # API on localhost:8000
pytest                           # 46 tests, no key / network needed
npx newman run docs/postman/agent-harness.postman_collection.json --timeout-request 120000
```

## 3. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | **required** | Chat model + embeddings |
| `MODEL` | `openai:gpt-6-luna` | Chat model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embeddings |
| `MAX_STEPS` / `MAX_SECONDS` | `10` / `60` | Loop limits |
| `TOOL_TIMEOUT_SECONDS` / `TOOL_MAX_RETRIES` | `5` / `2` | Tool timeout and retries |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://localhost:6333` / `knowledge_base` | Vector store (compose sets the URL) |
| `KNOWLEDGE_BASE_DIR` / `TRACE_DIR` | `knowledge_base` / `traces` | Folders |
| `API_PORT` | `8000` | Host port (compose) |

## 4. Limitations

- Runs are in memory: a restart loses them, including pending approvals; single process.
- No auth or rate limit; approvals record no approver and never expire.
- `POST /runs` blocks until the run ends or pauses; no streaming or cancel.
- A timed-out tool thread keeps running; the time limit can overshoot by one step.
- Knowledge base: one vector per file, no chunking; changes apply on restart; synthetic data.
- Traces are local files without rotation or redaction; no metrics or health endpoint.

## 5. Future improvements

1. **Durable state:** Postgres (`PostgresSaver` + `runs`, `approvals`, `run_events` tables).
2. **Auth:** API keys / OIDC, approver role, rate and token limits.
3. **Async runs:** job queue, `GET /runs`, cancel, streaming, Slack notice when approval is needed.
4. **Real integrations:** Prometheus for status, PagerDuty / Jira for incidents with idempotency keys.
5. **Observability:** OpenTelemetry / LangSmith, metrics, `/healthz`.
6. **Knowledge base:** ingest from Confluence / Git, chunking, hybrid search.
7. **Evaluation:** scenario suite scored in CI (right tool, right severity).
