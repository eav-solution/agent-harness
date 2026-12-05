FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml ./
COPY agent_harness ./agent_harness
RUN pip install --no-cache-dir .
COPY knowledge_base ./knowledge_base

RUN useradd --create-home app && mkdir -p /app/traces && chown app /app/traces
USER app

EXPOSE 8000
CMD ["uvicorn", "--factory", "agent_harness.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
