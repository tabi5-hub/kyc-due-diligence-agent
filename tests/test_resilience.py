"""Model resilience, offline: a fake model that returns 503, retry config, fallback, friendly text."""

import asyncio
import importlib
import logging
import sys

import pytest
from google.adk.agents.run_config import RunConfig
from google.adk.models import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import errors, types
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents.kyc_agent import resilience, tracing
from agents.kyc_agent.resilience import FRIENDLY_MESSAGE, ModelFallback


def api_error(code, status="UNAVAILABLE"):
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": "This model is currently experiencing high demand.",
                                "status": status}})


def text_response(text):
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


class FakeLlm(BaseLlm):
    """A model that fails with `error` or answers `answer`; counts its calls."""

    error: object = None
    answer: str = "fallback answer"
    calls: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.calls.append(llm_request.model)
        if self.error is not None:
            raise self.error
        yield text_response(self.answer)


def request():
    return LlmRequest(model="primary-model", contents=[types.Content(role="user", parts=[types.Part(text="hi")])])


def run(callback, error, req=None):
    return asyncio.run(callback(None, req or request(), error))


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


def run_in_span(spans, callback, error):
    tracer, exporter = spans
    with tracer.start_as_current_span("call_llm"):
        result = run(callback, error)
    return result, exporter.get_finished_spans()[0].attributes


# ---- retry configuration ----

def test_primary_model_retries_429_and_503_with_exponential_backoff():
    opts = resilience.primary_model("m").retry_options
    assert opts.attempts == 3 and opts.exp_base == 2.0 and opts.initial_delay == 1.0
    assert opts.max_delay == 8.0 and set(opts.http_status_codes) == {429, 503}


def test_the_agent_uses_the_retrying_primary_model_and_the_fallback_callbacks(monkeypatch):
    monkeypatch.setenv("KYC_MODEL", "model-from-env")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    import agents.kyc_agent.agent as agent

    agent = importlib.reload(agent)
    root = agent.root_agent
    assert root.model.model == "model-from-env" and root.model.retry_options.attempts == 3
    assert isinstance(root.on_model_error_callback, ModelFallback)
    assert root.after_model_callback is resilience.record_primary_answer


# ---- fallback model ----

def test_503_from_the_primary_is_answered_by_the_fallback_model(monkeypatch, spans):
    monkeypatch.setenv("KYC_FALLBACK_MODEL", "fallback-from-env")
    fake = FakeLlm(model="x", calls=[])
    callback = ModelFallback(factory=lambda name: fake)
    response, attrs = run_in_span(spans, callback, api_error(503))
    assert response.content.parts[0].text == "fallback answer"
    assert fake.calls == ["fallback-from-env"]  # the request was re-targeted to the fallback model
    assert response.custom_metadata[resilience.MARK] == "fallback-from-env"
    assert attrs["kyc.answered_by_model"] == "fallback-from-env" and attrs["kyc.model_fallback_used"] is True
    assert attrs["langfuse.observation.metadata.answered_by_model"] == "fallback-from-env"
    assert attrs["langfuse.observation.metadata.model_fallback_used"] is True


def test_429_and_5xx_also_use_the_fallback(monkeypatch):
    monkeypatch.delenv("KYC_FALLBACK_MODEL", raising=False)
    for code, status in [(429, "RESOURCE_EXHAUSTED"), (500, "INTERNAL"), (502, "BAD_GATEWAY"), (504, "DEADLINE")]:
        fake = FakeLlm(model="x", calls=[])
        got = run(ModelFallback(factory=lambda name: fake), api_error(code, status))
        assert got.content.parts[0].text == "fallback answer"
        assert fake.calls == ["gemini-3.1-flash-lite"]  # the default when KYC_FALLBACK_MODEL is unset


def test_fallback_model_name_default_and_override(monkeypatch):
    monkeypatch.delenv("KYC_FALLBACK_MODEL", raising=False)
    assert resilience.fallback_name() == "gemini-3.1-flash-lite"
    monkeypatch.setenv("KYC_FALLBACK_MODEL", "other-model")
    assert resilience.fallback_name() == "other-model"


def test_the_fallback_is_logged(monkeypatch, caplog):
    monkeypatch.setenv("KYC_FALLBACK_MODEL", "fb")
    with caplog.at_level(logging.WARNING):
        run(ModelFallback(factory=lambda name: FakeLlm(model="x", calls=[])), api_error(503))
    text = caplog.text
    assert "Trying fallback model fb" in text and "Fallback model fb answered" in text


# ---- both fail: a short friendly message, never the raw error ----

def test_both_models_failing_gives_a_friendly_message_not_error_json(spans):
    broken = FakeLlm(model="x", calls=[], error=api_error(503))
    response, attrs = run_in_span(spans, ModelFallback(factory=lambda name: broken), api_error(503))
    text = response.content.parts[0].text
    assert text == FRIENDLY_MESSAGE
    for raw in ("503", "UNAVAILABLE", "{", "error", "high demand"):
        assert raw not in text
    assert response.error_code is None
    assert attrs["kyc.answered_by_model"] == "none" and attrs["kyc.model_fallback_used"] is True


def test_a_fallback_that_returns_nothing_also_gives_the_friendly_message():
    class Empty(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            if False:
                yield None

    response = run(ModelFallback(factory=lambda name: Empty(model="x")), api_error(503))
    assert response.content.parts[0].text == FRIENDLY_MESSAGE


@pytest.mark.parametrize("error", [api_error(400, "INVALID_ARGUMENT"), api_error(401, "UNAUTHENTICATED"),
                                   ValueError("bug"), KeyError("x")])
def test_other_errors_are_not_hidden(error):
    called = []
    assert run(ModelFallback(factory=lambda name: called.append(name)), error) is None
    assert called == []


# ---- the primary's own answer is tagged too ----

def test_a_normal_answer_is_tagged_with_the_primary_model(monkeypatch, spans):
    monkeypatch.setenv("KYC_MODEL", "primary-from-env")
    tracer, exporter = spans
    with tracer.start_as_current_span("call_llm"):
        assert resilience.record_primary_answer(None, text_response("hi")) is None
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["kyc.answered_by_model"] == "primary-from-env" and attrs["kyc.model_fallback_used"] is False
    assert attrs["langfuse.observation.metadata.answered_by_model"] == "primary-from-env"


def test_a_fallback_answer_is_not_relabelled_as_primary(monkeypatch, spans):
    tracer, exporter = spans
    answered = text_response("x")
    answered.custom_metadata = {resilience.MARK: "fb"}
    with tracer.start_as_current_span("call_llm"):
        resilience.record_primary_answer(None, answered)
    assert "kyc.answered_by_model" not in exporter.get_finished_spans()[0].attributes


# ---- end to end through ADK's real call loop with a fake model that returns 503 ----

def run_agent(monkeypatch, primary_error, fallback):
    monkeypatch.setenv("KYC_MODEL", "primary")
    monkeypatch.setenv("KYC_FALLBACK_MODEL", "fb")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    import agents.kyc_agent.agent as agent_module

    agent_module = importlib.reload(agent_module)
    agent = agent_module.root_agent.model_copy(update={
        "model": FakeLlm(model="primary", calls=[], error=primary_error),
        "on_model_error_callback": ModelFallback(factory=lambda name: fallback)})
    runner = InMemoryRunner(agent=agent, app_name="t")

    async def go():
        session = await runner.session_service.create_session(app_name="t", user_id="u")
        message = types.Content(role="user", parts=[types.Part(text="Run due diligence on Harbourlight Logistics Ltd")])
        return [e async for e in runner.run_async(user_id="u", session_id=session.id, new_message=message,
                                                  run_config=RunConfig())]

    return asyncio.run(go())


def final_text(events):
    return "".join(p.text or "" for e in events if e.is_final_response() and e.content for p in e.content.parts)


def test_adk_loop_primary_503_then_fallback_answers(monkeypatch):
    fallback = FakeLlm(model="fb", calls=[], answer="answer from the fallback")
    events = run_agent(monkeypatch, api_error(503), fallback)
    assert final_text(events) == "answer from the fallback"
    assert fallback.calls == ["fb"]


def test_adk_loop_both_503_shows_friendly_text(monkeypatch):
    events = run_agent(monkeypatch, api_error(503), FakeLlm(model="fb", calls=[], error=api_error(503)))
    assert final_text(events) == FRIENDLY_MESSAGE


# ---- Langfuse environment "eval" ----

def test_adk_eval_sets_the_langfuse_environment_to_eval(monkeypatch):
    monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)
    monkeypatch.setattr(sys, "argv", ["/x/.venv/bin/adk", "eval", "agents/kyc_agent", "set.json"])
    assert tracing.running_adk_eval() and tracing.set_environment() == "eval"


def test_adk_web_and_pytest_keep_the_default_environment(monkeypatch):
    for argv in (["/x/.venv/bin/adk", "web", "agents"], ["pytest"], ["adk"]):
        monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)
        monkeypatch.setattr(sys, "argv", argv)
        assert not tracing.running_adk_eval() and tracing.set_environment() is None


def test_an_environment_you_set_yourself_wins(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "staging")
    monkeypatch.setattr(sys, "argv", ["adk", "eval", "a", "b"])
    assert tracing.set_environment() == "staging"


# ---- retry settings that apply under adk web AND adk eval ----

def adk_request(config):
    """Build a request config the way ADK does from the agent's generate_content_config."""
    from google.adk.flows.llm_flows.core._utils import copy_request_scoped_fields

    return LlmRequest(model="m", config=copy_request_scoped_fields(config))


def test_agent_puts_the_retry_options_on_every_request(monkeypatch):
    monkeypatch.setenv("KYC_MODEL", "model-from-env")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    import agents.kyc_agent.agent as agent

    config = importlib.reload(agent).root_agent.generate_content_config
    assert config.temperature == 0
    opts = adk_request(config).config.http_options.retry_options
    assert opts.attempts == 3 and set(opts.http_status_codes) == {429, 503}


def test_adk_evals_default_retry_options_do_not_replace_ours(monkeypatch):
    # adk eval runs EnsureRetryOptionsPlugin, which calls this helper on every request.
    from google.adk.evaluation._retry_options_utils import add_default_retry_options_if_not_present

    request = adk_request(resilience.generate_config(temperature=0))
    add_default_retry_options_if_not_present(request)
    opts = request.config.http_options.retry_options
    assert (opts.attempts, opts.initial_delay, opts.max_delay) == (3, 1.0, 8.0)


def test_without_ours_adk_eval_would_use_7_tries_and_120_s(monkeypatch):
    # The control case: the eval default we avoid (seen on the smoke run's call_llm span).
    from google.adk.evaluation._retry_options_utils import add_default_retry_options_if_not_present

    request = adk_request(types.GenerateContentConfig(temperature=0))
    add_default_retry_options_if_not_present(request)
    opts = request.config.http_options.retry_options
    assert (opts.attempts, opts.initial_delay, opts.max_delay) == (7, 5.0, 120)
    assert resilience.worst_case_wait(opts) > 200  # minutes before a fallback could start


def test_fallback_starts_within_about_20_seconds_of_waits():
    opts = resilience.retry_options()
    assert resilience.worst_case_wait(opts) <= resilience.MAX_SECONDS_BEFORE_FALLBACK
    assert resilience.worst_case_wait(opts) == 5.0  # (1 + 1) + (2 + 1)
