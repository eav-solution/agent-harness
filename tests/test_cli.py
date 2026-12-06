from agent_harness.cli import main
from tests.conftest import INC, call, final


def answers(*values):
    it = iter(values)
    return lambda prompt="": next(it)


def test_cli_approve_flow(make_harness, capsys):
    h = make_harness([call("create_incident", INC), final("created INC-0001")])
    code = main(["open an incident for payment-api"], harness=h, input_fn=answers("y"))
    out = capsys.readouterr().out
    assert code == 0
    assert "created INC-0001" in out and "completed" in out
    assert len(h.backend.incidents) == 1


def test_cli_reject_flow(make_harness):
    h = make_harness([call("create_incident", INC), final("not created")])
    code = main(["open an incident"], harness=h, input_fn=answers("n", "not needed"))
    assert code == 0
    assert h.backend.incidents == []


def test_cli_no_terminal_rejects(make_harness):
    def eof(prompt=""):
        raise EOFError

    h = make_harness([call("create_incident", INC), final("not created")])
    assert main(["open an incident"], harness=h, input_fn=eof) == 0
    assert h.backend.incidents == []


def test_cli_empty_objective(make_harness, capsys):
    assert main(["   "], harness=make_harness([final()])) == 1
    assert "objective" in capsys.readouterr().err


def test_cli_missing_key(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("agent_harness.cli.load_dotenv", lambda *a, **k: None)
    assert main(["check auth-service"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
