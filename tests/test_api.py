from fastapi.testclient import TestClient

from agent_harness.api import create_app
from tests.conftest import call, final

INC = {"title": "payment-api degraded", "description": "p99 latency above 2s for 10 minutes", "severity": "high"}


def test_api_approval_roundtrip(make_harness):
    h = make_harness([call("create_incident", INC), final("created")])
    client = TestClient(create_app(h))
    r = client.post("/runs", json={"objective": "open an incident for payment-api"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "awaiting_approval"
    assert body["pending_approval"][0]["args"] == INC
    run_id = body["run_id"]
    r = client.post(f"/runs/{run_id}/approval", json={"approved": True})
    assert r.status_code == 200 and r.json()["status"] == "completed"
    assert client.get(f"/runs/{run_id}").json()["status"] == "completed"
    assert len(h.backend.incidents) == 1


def test_api_404_and_409(make_harness):
    client = TestClient(create_app(make_harness([final()])))
    assert client.get("/runs/nope").status_code == 404
    assert client.post("/runs/nope/approval", json={"approved": True}).status_code == 404
    run_id = client.post("/runs", json={"objective": "x"}).json()["run_id"]
    assert client.post(f"/runs/{run_id}/approval", json={"approved": True}).status_code == 409


def test_api_rejects_blank_objective(make_harness):
    client = TestClient(create_app(make_harness([final()])))
    assert client.post("/runs", json={"objective": "   "}).status_code == 422
    assert client.post("/runs", json={}).status_code == 422
