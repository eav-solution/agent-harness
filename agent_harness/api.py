"""HTTP API. Run with: uvicorn --factory agent_harness.api:create_app"""

from __future__ import annotations

import logging
import sys

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from agent_harness.config import API_KEY_ERROR, has_api_key
from agent_harness.harness import Harness, RunNotFound, RunResult, RunStateError


class RunRequest(BaseModel):
    objective: str = Field(min_length=1, max_length=4000)

    @field_validator("objective")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("objective must not be blank")
        return v.strip()


class ApprovalRequest(BaseModel):
    approved: bool
    comment: str | None = Field(default=None, max_length=1000)


def create_app(harness: Harness | None = None) -> FastAPI:
    if harness is None:
        load_dotenv()
        if not has_api_key():
            print(f"Error: {API_KEY_ERROR}", file=sys.stderr)
            raise SystemExit(2)
        harness = Harness()
        harness.warm_up()

    log = logging.getLogger("agent_harness")  # uvicorn configures only its own loggers
    if not log.handlers:
        log.addHandler(logging.StreamHandler())
        log.setLevel(logging.INFO)

    app = FastAPI(title="Ops Agent Harness")

    def run_or_404(fn, *args, **kwargs) -> RunResult:
        try:
            return fn(*args, **kwargs)
        except RunNotFound:
            raise HTTPException(404, "run not found") from None
        except RunStateError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/runs")
    def start_run(req: RunRequest) -> RunResult:
        return harness.start(req.objective)

    @app.post("/runs/{run_id}/approval")
    def approve(run_id: str, req: ApprovalRequest) -> RunResult:
        return run_or_404(harness.resume, run_id, approved=req.approved, comment=req.comment)

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> RunResult:
        return run_or_404(harness.get, run_id)

    return app
