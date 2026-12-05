# Agent Harness cho Operations Assistant — Design

Ngày: 2026-12-05

## 1. Mục đích

Bài tập đánh giá năng lực thiết kế agent harness: vòng lặp LLM ↔ tool, state, xử lý lỗi, safety control, observability, test. Người chấm đọc code, chạy test, có thể chạy CLI/API với key của họ.

Ưu tiên: mỗi tiêu chí chấm map thấy rõ vào một chỗ cụ thể trong code. Đơn giản, không phức tạp hóa.

## 2. Mục tiêu / không mục tiêu / anti-goal

**Mục tiêu** (từ đề bài + output requirements):
- Nhận objective qua **cả CLI và HTTP API**.
- Vòng lặp LLM ↔ tool, gọi **LLM thật**.
- Validate input + output của tool.
- Giữ state + lịch sử thực thi.
- Xử lý lỗi tool, timeout, retry, LLM trả output sai định dạng.
- Chặn vòng lặp vô hạn bằng giới hạn bước + thời gian.
- Bắt buộc người dùng duyệt trước `create_incident`.
- Log/trace mỗi lần chạy.
- 3 mock tool.
- Test: thành công, tool lỗi, approval, giới hạn thực thi.
- README ngắn, dễ hiểu: cách chạy + test.

**Không mục tiêu:** lưu run qua restart server, auth cho API, nhiều user, streaming, UI, tối ưu image Docker (bổ sung sau theo yêu cầu: `docker-compose.yml` chạy API + Qdrant), tích hợp hệ thống incident thật.

**Anti-goal** (chạy được vẫn coi là hỏng):
- Over-engineering: abstraction thừa, nhiều file/lớp không cần.
- Test gọi mạng / cần API key.
- Có đường nào gọi `create_incident` mà không qua duyệt.
- Dùng API deprecated (`create_react_agent`).

## 3. Ràng buộc (người dùng đã chốt)

- Python.
- **`langchain.agents.create_agent`** (agent dựng sẵn trên LangGraph, LangChain v1+) + middleware. Không dùng `create_react_agent` (deprecated từ LangGraph v1).
- LLM: OpenAI qua `init_chat_model`, model mặc định `openai:gpt-6-luna` (ID `gpt-6-luna` đã đối chiếu tài liệu OpenAI). Key + model trong `.env` (có `.env.example`). Người dùng sẽ tự thêm key.
- Từ chối duyệt → báo LLM bị từ chối, LLM tự viết câu trả lời cuối; **cấm hỏi duyệt lại `create_incident` trong cùng run**.

## 4. Approaches đã xét

| Cách | Trade-off | Kết quả |
|---|---|---|
| A. Agent dựng sẵn + middleware (`create_agent`) | Ít code, middleware có sẵn phủ approval / limit / retry; phần thiếu tự viết middleware nhỏ | **Người dùng chọn** |
| B. Tự dựng `StateGraph` (agent → guard → approval → tools) | Kiểm soát hoàn toàn, thấy rõ loop; nhiều code hơn | Không chọn |
| C. Tự viết loop không LangGraph | Trái ràng buộc LangGraph | Loại |

Ban đầu người dùng chọn `create_react_agent`; recon phát hiện nó deprecated, người dùng đồng ý chuyển sang `create_agent`.

## 5. Thiết kế

### 5.1 Cấu trúc file

```
agent_harness/
  __init__.py
  config.py       # đọc .env: model, limits
  tools.py        # 3 mock tool, Pydantic schema input/output, timeout wrapper, lỗi tùy biến
  middleware.py   # middleware tự viết: time limit, malformed guard, rejection guard, trace
  harness.py      # build_agent(model=None), Harness.start / resume / get
  cli.py          # python -m agent_harness.cli "objective"
  api.py          # FastAPI app
tests/
  conftest.py     # fake chat model theo kịch bản, fixture harness
  test_tools.py
  test_harness.py
  test_api.py
.env.example
pyproject.toml
README.md
```

Dependencies: `langchain` (>=1.x), `langchain-openai`, `langgraph`, `qdrant-client`, `fastapi`, `uvicorn`, `pydantic`, `python-dotenv`. Dev: `pytest`, `httpx` (TestClient).

### 5.2 Lõi: `Harness`

CLI và API là vỏ mỏng trên cùng lõi:

- `start(objective) -> RunResult`: tạo `run_id` (uuid), dùng làm `thread_id`, invoke agent tới khi xong hoặc interrupt.
- `resume(run_id, approved: bool, comment: str | None) -> RunResult`: map sang `Command(resume={"decisions": [...]})`, invoke tiếp.
- `get(run_id) -> RunResult`: đọc state hiện tại.

`RunResult`: `run_id`, `status`, `final_answer`, `pending_approval` (danh sách tool call `create_incident` đang chờ: name + args), `history` (các lần gọi tool: tên, args, kết quả/lỗi, số lần thử, thời gian), `steps` (số lần gọi model), `trace_path`.

**Status:** `running` | `awaiting_approval` | `completed` | `failed` | `limit_exceeded`.

State: messages trong checkpoint (`MemorySaver`, in-memory) + registry `dict[run_id → metadata]` (objective, status, thời điểm bắt đầu). Restart mất run đang chờ — chấp nhận (ponytail comment ghi đường nâng cấp: `SqliteSaver`).

`build_agent` nhận `model` tùy chọn để test inject fake model; mặc định `init_chat_model(settings.model)`.

### 5.3 Middleware (thứ tự quan trọng)

Có sẵn:
- `HumanInTheLoopMiddleware(interrupt_on={"create_incident": {"allowed_decisions": ["approve", "reject"]}})`. Không cho `edit` (giữ đơn giản). Batched mode: một quyết định của người dùng áp cho mọi `create_incident` đang chờ trong lượt đó.
- `ModelCallLimitMiddleware(thread_limit=MAX_STEPS, exit_behavior="end")` — đếm qua cả lần resume (thread = run).
- `ToolCallLimitMiddleware` — giới hạn tổng tool call / run (vd `MAX_STEPS * 2`) như lưới an toàn.
- `ToolRetryMiddleware(max_retries=TOOL_MAX_RETRIES, retry_on=(ToolTimeoutError, TransientToolError), on_failure="continue")` — chỉ retry lỗi tạm thời; lỗi validation không retry. Hết lượt → ToolMessage lỗi gửi LLM.
- `ModelRetryMiddleware` — retry lỗi gọi API LLM.

Tự viết (mỗi cái nhỏ):
- **TimeLimit**: trước mỗi lần gọi model, nếu thời gian chạy vượt `MAX_SECONDS` → kết thúc run, status `limit_exceeded`. Thời gian chờ người duyệt **không tính** (đo theo từng lần invoke: start và mỗi resume có ngân sách riêng).
- **MalformedResponseGuard**: sau mỗi lần gọi model, nếu AIMessage có `invalid_tool_calls` (JSON args hỏng) hoặc rỗng hoàn toàn (không text, không tool call) → thêm message phản hồi lỗi, quay lại model; quá `MAX_MALFORMED_RETRIES` (mặc định 2) liên tiếp → status `failed`. Tool không tồn tại / args sai schema: tool node của `create_agent` đã trả lỗi về model — builder xác nhận hành vi này và có test.
- **PreApprovalGuard**: chạy **trước** interrupt của HITL, cho mọi `create_incident` mà model yêu cầu:
  - args sai schema (vd `severity="urgent"`) → trả ToolMessage lỗi validation về LLM, **không** hỏi người duyệt (không bắt người duyệt một call chắc chắn hỏng);
  - trong run đã có `create_incident` bị từ chối → trả ToolMessage "blocked: user rejected incident creation earlier in this run", không hỏi duyệt lại.
  Call đã bị guard xử lý không được tới HITL. Thứ tự với HITL phải cố định và có test.
- **Trace**: ghi JSONL vào `traces/<run_id>.jsonl` + log gọn ra console (stdlib `logging`). Sự kiện: `run_started`, `model_call` (latency, tool calls yêu cầu, token usage nếu có), `tool_call` (mỗi lần thử: args, kết quả/lỗi, latency, attempt), `approval_requested`, `approval_decision`, `limit_hit`, `malformed_response`, `run_finished` (status). Đặt **bên trong** ToolRetry để từng attempt được ghi.

Harness suy ra status cuối từ state (vd limit middleware đã kích hoạt, cờ failed của guard) — builder chọn cách đọc cụ thể.

### 5.4 Mock tools (`tools.py`)

Mỗi tool: Pydantic `args_schema` cho input, Pydantic model cho output (wrapper validate output; sai → `ToolOutputError`, không retry). Timeout: wrapper chạy tool trong `ThreadPoolExecutor`, `future.result(timeout=TOOL_TIMEOUT_SECONDS)` → `ToolTimeoutError` (ponytail comment: thread bị bỏ chạy tiếp, chấp nhận cho mock).

- `search_knowledge_base(query)`: `query` 1–200 ký tự. **Vector search trên Qdrant local** (người dùng yêu cầu).
  - Dữ liệu: 4–5 runbook mẫu (payment-api, database failover, severity guide, on-call escalation…), tự nạp ở lần gọi tool đầu tiên nếu collection chưa có (lazy — Qdrant chưa chạy thì các tool khác vẫn dùng được).
  - Embedding chạy thật: OpenAI `text-embedding-3-small` (dùng chung key). Hàm embedding được inject; test dùng embedding giả xác định, không mạng.
  - Trả tối đa 3 kết quả `{title, snippet, score}`, lọc theo ngưỡng score (dưới ngưỡng → rỗng).
  - Lỗi Qdrant/embedding (kết nối, timeout) → `TransientToolError` (được retry).
  - Chế độ Qdrant: **server chạy bằng Docker** (người dùng chốt), `QdrantClient(url=QDRANT_URL)`, mặc định `http://localhost:6333`. README hướng dẫn `docker run -p 6333:6333 qdrant/qdrant`. Test dùng `QdrantClient(":memory:")` — không cần Docker khi chạy test.
- `get_service_status(service_name)`: `service_name` regex `^[a-z0-9-]{1,50}$`. Dữ liệu:
  - `payment-api`: degraded · `auth-service`: operational · `search-service`: down
  - `flaky-service`: lần gọi đầu mỗi run ném `TransientToolError`, sau đó OK → demo retry
  - `slow-service`: ngủ lâu hơn timeout → demo timeout
  - `corrupt-service`: trả payload sai schema → demo output validation
  - tên khác → `ToolInputError("unknown service")`, trả về LLM, không retry
  - Output: `{service_name, status: operational|degraded|down, details, checked_at}`.
- `create_incident(title, description, severity)`: `title` 5–120, `description` 10–2000, `severity` ∈ `low|medium|high|critical`. Lưu vào list in-memory, trả `{incident_id: "INC-xxxx", status: "created", ...}`.

Trạng thái "lần gọi đầu" của `flaky-service` phải reset được trong test.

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

`python-dotenv` + `os.getenv` với default. Không dùng pydantic-settings.

### 5.6 CLI

`python -m agent_harness.cli "Check payment-api and open an incident if it is degraded"`

In từng bước gọn (tool gì, kết quả tóm tắt). Gặp interrupt: in title / description / severity, hỏi `Approve? [y/N]`, nếu N hỏi lý do tùy chọn. Cuối: câu trả lời, status, run_id, đường dẫn trace. Exit code 0 nếu `completed`, khác 0 nếu không.

### 5.7 HTTP API (FastAPI)

- `POST /runs` body `{objective}` → `RunResult` (`completed` hoặc `awaiting_approval` …).
- `POST /runs/{run_id}/approval` body `{approved: bool, comment?: str}` → `RunResult`. 404 nếu run không tồn tại, 409 nếu run không ở `awaiting_approval`.
- `GET /runs/{run_id}` → `RunResult`.
- Lỗi validation body: 422 mặc định của FastAPI.

Endpoint sync (FastAPI chạy trong threadpool). Một process.

### 5.8 System prompt

Ngắn: trợ lý vận hành; dùng tool để tra trạng thái / runbook trước khi kết luận; chỉ đề xuất `create_incident` khi có bằng chứng sự cố và phù hợp objective; chọn severity theo severity guide; nếu bị từ chối thì không thử lại, tóm tắt tình hình.

### 5.9 Test (pytest, không mạng)

Fake chat model theo kịch bản trong `conftest.py` (trả lần lượt các AIMessage định sẵn; hỗ trợ `bind_tools`). Mỗi test reset dữ liệu mock.

Tối thiểu:
1. **Thành công**: gọi `get_service_status("auth-service")` rồi trả lời → `completed`, history có tool call, file trace có `run_started` … `run_finished`.
2. **Tool lỗi**: `flaky-service` retry rồi OK (history có 2 attempt); `slow-service` timeout hết retry → ToolMessage lỗi, run vẫn `completed`; service lạ → lỗi validation về LLM, không retry; `corrupt-service` → lỗi output validation.
3. **Input validation**: `create_incident` với severity `"urgent"` → lỗi về LLM, **không interrupt**, tool không chạy; `get_service_status` tên sai regex → lỗi về LLM.
3b. **Knowledge base**: Qdrant `:memory:` + embedding giả → query khớp runbook trả đúng tài liệu; query không liên quan → rỗng.
4. **LLM sai định dạng**: `invalid_tool_calls` một lần → phục hồi `completed`; liên tục → `failed`.
5. **Approval**: approve → incident được tạo; reject → không có incident, có câu trả lời cuối; sau reject model gọi lại `create_incident` → bị chặn, không interrupt lần hai.
6. **Giới hạn**: model gọi tool mãi → `limit_exceeded` tại `MAX_STEPS`; `MAX_SECONDS` nhỏ + bước chậm → `limit_exceeded`.
7. **API**: `POST /runs` → `awaiting_approval` → `POST /approval` → `completed`; 404 / 409.
8. **Live smoke test** (tùy chọn): gọi LLM thật, tự skip nếu không có `OPENAI_API_KEY`.

### 5.10 README

Tiếng Anh, ngắn: cài đặt (`pip install -e ".[dev]"`), tạo `.env`, chạy CLI, chạy API (kèm ví dụ `curl`), chạy test, sơ đồ ngắn map yêu cầu → chỗ trong code.

## 6. Để lại cho builder

- Cách đọc state để suy ra status cuối (limit / failed).
- Cách hiện thực từng middleware tự viết với API middleware của LangChain v1 (hooks `before_model` / `after_model` / `wrap_tool_call`, `jump_to`).
- Thứ tự middleware chính xác, miễn đúng các ràng buộc ở 5.3.
- Chi tiết fake model, nội dung runbook mẫu, định dạng log console.

## 7. Quyết định do tôi (Claude) đưa ra — người dùng chưa xác nhận riêng

- Python; FastAPI; `MemorySaver` in-memory.
- Chỉ approve/reject, không edit; một quyết định áp cho mọi call đang chờ trong lượt.
- Thời gian chờ duyệt không tính vào `MAX_SECONDS`.
- Giá trị limit mặc định ở 5.5.
- Mock service đặc biệt (`flaky`, `slow`, `corrupt`).
- Trace JSONL trong `traces/`.
- README tiếng Anh.
- Live smoke test tự skip.
- Validate args `create_incident` trước khi hỏi duyệt (từ builder check).
- Embedding OpenAI `text-embedding-3-small`; tự nạp runbook (lazy); ngưỡng score.
- Chỉ `docker run` trong README, không thêm docker-compose.
