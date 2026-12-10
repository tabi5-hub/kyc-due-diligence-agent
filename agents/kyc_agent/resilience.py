"""Model resilience: retry with backoff, then a fallback model, then a friendly message.

Order for one model call:
1. The primary model (`KYC_MODEL`) is called with retries and exponential backoff on HTTP 429 and
   503 (google-genai does this inside the call, see `primary_model`).
2. If it still fails with a temporary error (429, 500, 502, 503, 504), `ModelFallback` (the
   agent's `on_model_error_callback`) calls the fallback model (`KYC_FALLBACK_MODEL`).
3. If that fails too, the user gets a short message, never the raw error JSON.
Any other error (bad request, bad key) is not hidden: it is raised as before.

Which model answered is written to the call_llm span (`kyc.answered_by_model`,
`kyc.model_fallback_used`; in Langfuse as the call_llm observation's metadata `answered_by_model`
and `model_fallback_used`) and to the log.
"""

import logging
import os

from google.adk.models import Gemini
from google.adk.models.llm_response import LlmResponse
from google.genai import errors, types
from opentelemetry import trace

logger = logging.getLogger(__name__)

# The default the project owner chose for KYC_FALLBACK_MODEL. KYC_MODEL has no default.
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"
TRANSIENT_CODES = {429, 500, 502, 503, 504}
RETRY_CODES = [429, 503]
FRIENDLY_MESSAGE = ("The AI model is very busy right now, so I could not finish this step. "
                    "Nothing was changed or finalized. Please try again in a minute.")
MARK = "kyc_answered_by_model"
LANGFUSE_META = "langfuse.observation.metadata."


def retry_options() -> types.HttpRetryOptions:
    """3 tries in total: wait about 1 s, then about 2 s (exponential, with jitter), max 8 s."""
    return types.HttpRetryOptions(attempts=3, initial_delay=1.0, max_delay=8.0, exp_base=2.0,
                                  jitter=1.0, http_status_codes=RETRY_CODES)


MAX_SECONDS_BEFORE_FALLBACK = 20


def worst_case_wait(opts: types.HttpRetryOptions) -> float:
    """Longest total wait between the tries (exponential backoff plus full jitter, each wait capped
    at max_delay), i.e. how long the retries can delay the fallback, not counting request time."""
    # Unset fields take google-genai's documented defaults.
    attempts = opts.attempts if opts.attempts is not None else 5
    initial = opts.initial_delay if opts.initial_delay is not None else 1.0
    base = opts.exp_base if opts.exp_base is not None else 2.0
    jitter = opts.jitter if opts.jitter is not None else 1.0
    cap = opts.max_delay if opts.max_delay is not None else 60.0
    return sum(min(initial * base ** i + jitter, cap) for i in range(attempts - 1))


def generate_config(**kwargs) -> types.GenerateContentConfig:
    """The agent's generate_content_config, with our retry options on every request.

    Why on the request and not only on the client: `adk eval` adds its own retry options
    (7 tries, 5 s first wait, 120 s max) to any request that has none, and google-genai lets
    request options win over client options. With ours on the request, ADK leaves them alone
    (it only fills an empty slot), so `adk web` and `adk eval` retry the same way."""
    return types.GenerateContentConfig(**kwargs,
                                       http_options=types.HttpOptions(retry_options=retry_options()))


def primary_model(name: str) -> Gemini:
    return Gemini(model=name, retry_options=retry_options())


def fallback_name() -> str:
    return os.environ.get("KYC_FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL


def is_transient(error: BaseException) -> bool:
    return isinstance(error, errors.APIError) and error.code in TRANSIENT_CODES


def _tag_span(model_name: str, fallback_used: bool) -> None:
    span = trace.get_current_span()
    span.set_attribute("kyc.answered_by_model", model_name)
    span.set_attribute("kyc.model_fallback_used", fallback_used)
    # Langfuse shows only these prefixed attributes as the observation's metadata.
    span.set_attribute(LANGFUSE_META + "answered_by_model", model_name)
    span.set_attribute(LANGFUSE_META + "model_fallback_used", fallback_used)


def _friendly() -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=FRIENDLY_MESSAGE)]),
                       custom_metadata={MARK: None, "kyc_model_unavailable": True})


class ModelFallback:
    """on_model_error_callback. `factory(name)` builds the fallback model (a test passes a fake)."""

    def __init__(self, factory=primary_model):
        self._factory = factory

    async def __call__(self, callback_context, llm_request, error) -> LlmResponse | None:
        if not is_transient(error):
            return None
        name = fallback_name()
        logger.warning("Primary model failed (%s %s). Trying fallback model %s.",
                       type(error).__name__, getattr(error, "code", ""), name)
        try:
            request = llm_request.model_copy(deep=True)
            request.model = name
            last = None
            async for response in self._factory(name).generate_content_async(request, stream=False):
                last = response
            if last is None or last.error_code or not (last.content and last.content.parts):
                raise RuntimeError("fallback model returned no usable answer")
        except Exception as fallback_error:  # noqa: BLE001 - any failure here ends in the friendly text
            logger.error("Fallback model %s failed too: %s", name, type(fallback_error).__name__)
            _tag_span("none", True)
            return _friendly()
        logger.warning("Fallback model %s answered.", name)
        _tag_span(name, True)
        last.custom_metadata = {**(last.custom_metadata or {}), MARK: name}
        return last


def record_primary_answer(callback_context, llm_response) -> None:
    """after_model_callback: tag the span with the primary model when it answered itself."""
    if not (llm_response.custom_metadata or {}).get(MARK) and not llm_response.partial:
        _tag_span(os.environ.get("KYC_MODEL", ""), False)
    return None
