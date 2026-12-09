"""Langfuse tracing for Google ADK, started once per process.

`init_tracing()` is safe to call many times. `adk web` re-imports the agent module on reload,
and the instrumentor is a process-wide singleton, so we check whether it is already active
instead of patching ADK a second time. With no Langfuse keys it does nothing (tests, CI).
"""

import logging
import os

from langfuse import get_client
from openinference.instrumentation.google_adk import GoogleADKInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor

logger = logging.getLogger(__name__)

_REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
TRACE_NAME = "kyc-due-diligence"


class TraceNamer(SpanProcessor):
    """Stamps every span with the Langfuse trace name.

    Why: under `adk web` the `invocation [kyc_agent]` span points to a parent span that is never
    sent to Langfuse, so the trace has no root to take a name from and shows as "Unknown".
    Langfuse reads `langfuse.trace.name` from the span attributes instead.
    """

    def on_start(self, span, parent_context=None):
        span.set_attribute("langfuse.trace.name", TRACE_NAME)


def _add_trace_namer() -> None:
    provider = trace.get_tracer_provider()
    if hasattr(provider, "add_span_processor") and not getattr(provider, "_kyc_namer", False):
        provider.add_span_processor(TraceNamer())
        provider._kyc_namer = True


def init_tracing() -> bool:
    """Turn tracing on. Returns True if ADK is instrumented after the call."""
    instrumentor = GoogleADKInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        return True  # already on (module reload): do nothing
    if not all(os.environ.get(name) for name in _REQUIRED):
        logger.info("Langfuse keys not set: tracing is off")
        return False
    # Reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL from the environment
    # and registers the OpenTelemetry exporter. EU cloud base URL: https://cloud.langfuse.com
    get_client()
    _add_trace_namer()
    instrumentor.instrument()
    return True
