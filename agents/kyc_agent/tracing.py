"""Langfuse tracing for Google ADK, started once per process.

`init_tracing()` is safe to call many times. `adk web` re-imports the agent module on reload,
and the instrumentor is a process-wide singleton, so we check whether it is already active
instead of patching ADK a second time. With no Langfuse keys it does nothing (tests, CI).
"""

import logging
import os

from langfuse import get_client
from openinference.instrumentation.google_adk import GoogleADKInstrumentor

logger = logging.getLogger(__name__)

_REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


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
    instrumentor.instrument()
    return True
