FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# exact versions from uv.lock: the harness relies on LangChain middleware details
COPY pyproject.toml uv.lock ./
COPY agent_harness ./agent_harness
RUN uv sync --frozen --no-dev --no-cache
COPY knowledge_base ./knowledge_base

RUN useradd --create-home app && mkdir -p /app/traces && chown app /app/traces
USER app

EXPOSE 8000
CMD ["uvicorn", "--factory", "agent_harness.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
