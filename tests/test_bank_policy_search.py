"""bank_policy_search with the subprocess mocked. No network, no LLM, no project 1 needed."""

import json
import subprocess

import pytest

from agents.kyc_agent.tools import bank_policy_search as mod


def fake_run(stdout="", stderr="", code=0):
    def run(command, **kwargs):
        run.command, run.kwargs = command, kwargs
        return subprocess.CompletedProcess(command, code, stdout, stderr)

    return run


@pytest.fixture
def kb(tmp_path, monkeypatch):
    monkeypatch.setenv("BANK_KB_PATH", str(tmp_path))
    monkeypatch.setenv("VIRTUAL_ENV", "/some/other/venv")
    return tmp_path


HIT = {"title": "Politically Exposed Persons Due Diligence Procedure",
       "source": "procedure-pep-due-diligence.md", "access_level": "compliance",
       "text": "Rate the customer high risk.", "score": 7.123456, "superseded_by": None,
       "chunk_id": "procedure-pep-due-diligence.md#2"}


def test_success_returns_citable_results(kb, monkeypatch):
    run = fake_run(stdout="noise\n" + json.dumps({"status": "ok", "hits": [HIT]}) + "\n")
    monkeypatch.setattr(mod.subprocess, "run", run)
    result = mod.bank_policy_search("former minister")
    assert result["status"] == "ok"
    assert result["results"] == [{
        "doc_id": "procedure-pep-due-diligence.md",
        "title": "Politically Exposed Persons Due Diligence Procedure",
        "chunk_id": "procedure-pep-due-diligence.md#2", "score": 7.123,
        "text": "Rate the customer high risk."}]


def test_runs_in_project_1_env_as_compliance_without_leaking_our_venv(kb, monkeypatch):
    run = fake_run(stdout=json.dumps({"status": "ok", "hits": []}))
    monkeypatch.setattr(mod.subprocess, "run", run)
    mod.bank_policy_search("anything")
    assert run.command[:6] == ["uv", "run", "--frozen", "--project", str(kb), "python"]
    assert run.command[-2:] == ["--role", "compliance"]
    assert "VIRTUAL_ENV" not in run.kwargs["env"]


def test_locked_index_is_unavailable_not_a_crash(kb, monkeypatch):
    locked = {"status": "unavailable",
              "reason": "Qdrant index is locked by another process: already accessed"}
    monkeypatch.setattr(mod.subprocess, "run", fake_run(stdout=json.dumps(locked)))
    result = mod.bank_policy_search("sanctions")
    assert result["status"] == "unavailable" and "locked" in result["reason"]
    assert "results" not in result


def test_timeout_is_unavailable(kb, monkeypatch):
    def boom(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(mod.subprocess, "run", boom)
    assert mod.bank_policy_search("x")["status"] == "unavailable"


def test_garbage_output_is_an_error(kb, monkeypatch):
    monkeypatch.setattr(mod.subprocess, "run", fake_run(stderr="Traceback...\nBoom", code=1))
    result = mod.bank_policy_search("x")
    assert result["status"] == "error" and "Boom" in result["reason"]


def test_missing_kb_path_is_unavailable(monkeypatch):
    monkeypatch.delenv("BANK_KB_PATH", raising=False)
    assert mod.bank_policy_search("x")["status"] == "unavailable"


def test_empty_query_never_starts_a_process(kb, monkeypatch):
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("should not run"))
    assert mod.bank_policy_search("  ")["status"] == "error"


def test_returned_doc_ids_are_recorded_in_state_for_citation_checks(kb, monkeypatch):
    from agents.kyc_agent.tools import _state
    from tests.helpers import FakeToolContext

    monkeypatch.setattr(mod.subprocess, "run", fake_run(stdout=json.dumps({"status": "ok", "hits": [HIT]})))
    ctx = FakeToolContext()
    assert mod.bank_policy_search("pep", ctx)["status"] == "ok"
    assert ctx.state[_state.RETRIEVED] == {
        "procedure-pep-due-diligence.md": "Politically Exposed Persons Due Diligence Procedure"}


def test_nothing_is_recorded_when_the_search_is_unavailable(kb, monkeypatch):
    from agents.kyc_agent.tools import _state
    from tests.helpers import FakeToolContext

    locked = {"status": "unavailable", "reason": "locked"}
    monkeypatch.setattr(mod.subprocess, "run", fake_run(stdout=json.dumps(locked)))
    ctx = FakeToolContext()
    assert mod.bank_policy_search("pep", ctx)["status"] == "unavailable"
    assert _state.RETRIEVED not in ctx.state
