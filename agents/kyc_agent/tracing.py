"""Langfuse tracing for Google ADK, started once per process.

`init_tracing()` is safe to call many times. `adk web` re-imports the agent module on reload,
and the instrumentor is a process-wide singleton, so we check whether it is already active
instead of patching ADK a second time. With no Langfuse keys it does nothing (tests, CI).
"""

import logging
import os
import sys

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


def running_adk_eval() -> bool:
    """True when this process was started as `adk eval ...`."""
    argv = sys.argv
    return len(argv) > 1 and os.path.basename(argv[0]) in ("adk", "adk.exe") and argv[1] == "eval"


def set_environment() -> str | None:
    """Langfuse "environment" for this process: "eval" under `adk eval`, so eval traces do not mix
    with manual `adk web` runs. A value you set yourself in LANGFUSE_TRACING_ENVIRONMENT wins."""
    if not os.environ.get("LANGFUSE_TRACING_ENVIRONMENT") and running_adk_eval():
        os.environ["LANGFUSE_TRACING_ENVIRONMENT"] = "eval"
    return os.environ.get("LANGFUSE_TRACING_ENVIRONMENT")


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
    set_environment()  # before the client exists: it reads the variable once
    get_client()
    _add_trace_namer()
    instrumentor.instrument()
    return True
