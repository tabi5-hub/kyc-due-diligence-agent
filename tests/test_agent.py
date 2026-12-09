"""root_agent wiring. Imports only: no LLM call, no network."""

import importlib

import pytest

from agents.kyc_agent.tools.bank_policy_search import bank_policy_search
from agents.kyc_agent.tools.company_lookup import company_lookup
from agents.kyc_agent.tools.sanctions_check import sanctions_check


@pytest.fixture
def agent_module(monkeypatch):
    monkeypatch.setenv("KYC_MODEL", "model-name-from-env")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)  # tracing stays off in tests
    import agents.kyc_agent.agent as agent

    return importlib.reload(agent)


def test_root_agent_has_the_three_tools(agent_module):
    assert agent_module.root_agent.tools == [company_lookup, sanctions_check, bank_policy_search]


def test_model_comes_from_the_environment(agent_module):
    assert agent_module.root_agent.model == "model-name-from-env"


def test_missing_model_env_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("KYC_MODEL", raising=False)
    import agents.kyc_agent.agent as agent

    with pytest.raises(RuntimeError, match="KYC_MODEL"):
        importlib.reload(agent)


def test_instruction_follows_the_flow(agent_module):
    text = agent_module.INSTRUCTION
    order = [text.index(t) for t in ("company_lookup", "sanctions_check", "bank_policy_search")]
    assert order == sorted(order)
    assert "3 levels" in text and "DRAFT" in text


def test_no_model_name_is_hard_coded():
    from pathlib import Path

    source = Path("agents/kyc_agent/agent.py").read_text()
    assert "gemini" not in source.lower()


def test_tracing_is_a_noop_without_keys(monkeypatch):
    from agents.kyc_agent import tracing

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert tracing.init_tracing() is False


def test_tracing_instruments_once(monkeypatch):
    from agents.kyc_agent import tracing

    calls = []
    state = {"on": False}

    class Fake:
        @property
        def is_instrumented_by_opentelemetry(self):
            return state["on"]

        def instrument(self):
            calls.append("instrument")
            state["on"] = True

    monkeypatch.setattr(tracing, "GoogleADKInstrumentor", Fake)
    monkeypatch.setattr(tracing, "get_client", lambda: calls.append("client"))
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    assert tracing.init_tracing() and tracing.init_tracing()  # second call = reload
    assert calls == ["client", "instrument"]
