"""root_agent wiring. Imports only: no LLM call, no network."""

import importlib

import pytest

from google.adk.tools import FunctionTool


@pytest.fixture
def agent_module(monkeypatch):
    monkeypatch.setenv("KYC_MODEL", "model-name-from-env")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)  # tracing stays off in tests
    import agents.kyc_agent.agent as agent

    return importlib.reload(agent)


def tool_name(tool):
    return tool.name if isinstance(tool, FunctionTool) else tool.__name__


def test_root_agent_has_all_five_tools(agent_module):
    names = [tool_name(t) for t in agent_module.root_agent.tools]
    assert names == ["company_lookup", "sanctions_check", "assess_risk", "bank_policy_search",
                     "finalize_report"]


def test_finalize_report_requires_confirmation(agent_module):
    tool = agent_module.root_agent.tools[-1]
    assert isinstance(tool, FunctionTool) and tool._require_confirmation is True
    others = [t for t in agent_module.root_agent.tools[:-1] if isinstance(t, FunctionTool)]
    assert others == []


def test_callbacks_are_wired(agent_module):
    from agents.kyc_agent import callbacks

    agent = agent_module.root_agent
    assert agent.before_tool_callback is callbacks.confirm_with_exact_hint
    assert agent.after_tool_callback is callbacks.map_rejection


def test_model_comes_from_the_environment(agent_module):
    assert agent_module.root_agent.model.model == "model-name-from-env"


def test_missing_model_env_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("KYC_MODEL", raising=False)
    import agents.kyc_agent.agent as agent

    with pytest.raises(RuntimeError, match="KYC_MODEL"):
        importlib.reload(agent)


def test_instruction_follows_the_flow(agent_module):
    text = agent_module.INSTRUCTION
    order = [text.index(t) for t in ("1. Facts", "2. Ownership chain", "3. Screening",
                                     "4. Assessment", "5. Policy", "6. Write the draft",
                                     "TURN 2")]
    assert order == sorted(order)
    assert "3 levels" in text and "DRAFT" in text


def test_instruction_enforces_the_fixes_from_manual_testing(agent_module):
    text = " ".join(agent_module.INSTRUCTION.split())
    assert "You never choose or change the level" in text          # 1: code rates, not the LLM
    assert "unless a retrieved policy passage says it" in text  # 2: actions need citations
    assert 'Never write that identities' in text and "null" in text  # 3: no leaks, no overclaims
    assert "run no policy search" in text and "policy_queries" in text  # 4: only triggered topics
    assert "Do not call finalize_report in turn 1" in text


def test_no_model_name_is_hard_coded():
    from pathlib import Path

    source = Path("agents/kyc_agent/agent.py").read_text()
    assert "gemini" not in source.lower()
    # The one default is the owner's choice for KYC_FALLBACK_MODEL, in resilience.py only.
    resilience = Path("agents/kyc_agent/resilience.py").read_text()
    assert resilience.count("gemini-3.1-flash-lite") == 1 and "gemini-3.6" not in resilience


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


def test_trace_namer_names_every_span():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from agents.kyc_agent.tracing import TRACE_NAME, TraceNamer

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(TraceNamer())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span("invocation [kyc_agent]"):
        with tracer.start_as_current_span("call_llm"):
            pass
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert {s.attributes["langfuse.trace.name"] for s in spans} == {TRACE_NAME}
    assert TRACE_NAME == "kyc-due-diligence"


def test_tracing_adds_the_namer_once(monkeypatch):
    from agents.kyc_agent import tracing

    added = []

    class Provider:
        def add_span_processor(self, processor):
            added.append(processor)

    provider = Provider()
    monkeypatch.setattr(tracing.trace, "get_tracer_provider", lambda: provider)
    tracing._add_trace_namer()
    tracing._add_trace_namer()
    assert len(added) == 1 and isinstance(added[0], tracing.TraceNamer)


def test_adk_eval_can_load_the_agent(monkeypatch):
    """`adk eval` imports <agent dir>/__init__.py under the module name 'agent'."""
    import sys
    from pathlib import Path

    from google.adk.cli.cli_eval import _get_agent_module

    monkeypatch.setenv("KYC_MODEL", "model-name-from-env")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    path = Path(__file__).resolve().parents[1] / "agents" / "kyc_agent"
    before = set(sys.modules)
    try:
        module = _get_agent_module(str(path))
        holder = getattr(module, "agent", module)
        assert hasattr(holder, "root_agent") and holder.root_agent.name == "kyc_agent"
    finally:
        for name in set(sys.modules) - before:
            sys.modules.pop(name, None)
        sys.modules.pop("agent", None)


def test_importing_the_tools_does_not_need_the_model_env(monkeypatch):
    import subprocess
    import sys

    env = {k: v for k, v in __import__("os").environ.items() if k != "KYC_MODEL"}
    code = "import agents.kyc_agent.tools.company_lookup"
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0
