"""HTTP API: start -> approve -> get, and the error codes."""

import pytest
from fastapi.testclient import TestClient

from agent_harness import api
from tests.conftest import INC, call, final


def test_approval_roundtrip(make_harness):
    h = make_harness([call("create_incident", INC), final("created")])
    client = TestClient(api.create_app(h))
    body = client.post("/runs", json={"objective": "open an incident for payment-api"}).json()
    assert body["status"] == "awaiting_approval" and body["pending_approval"][0]["args"] == INC
    r = client.post(f"/runs/{body['run_id']}/approval", json={"approved": True})
    assert r.status_code == 200 and r.json()["status"] == "completed"
    assert client.get(f"/runs/{body['run_id']}").json()["status"] == "completed"
    assert len(h.backend.incidents) == 1


def test_error_codes(make_harness):
    client = TestClient(api.create_app(make_harness([final()])))
    assert client.post("/runs", json={"objective": "   "}).status_code == 422
    assert client.post("/runs", json={}).status_code == 422
    assert client.get("/runs/nope").status_code == 404
    assert client.post("/runs/nope/approval", json={"approved": True}).status_code == 404
    run_id = client.post("/runs", json={"objective": "x"}).json()["run_id"]
    assert client.post(f"/runs/{run_id}/approval", json={"approved": True}).status_code == 409


def test_missing_api_key_exits_cleanly(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(api, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit) as exc:
        api.create_app()
    assert exc.value.code == 2 and "OPENAI_API_KEY" in capsys.readouterr().err
