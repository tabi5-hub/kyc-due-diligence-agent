"""Agent callbacks around finalize_report and the model rate limit."""

import os
import threading
import time

from google.adk.tools import ToolContext

from .tools import _state
from .tools.finalize_report import blocked_response, build_hint, check_clearance

FINALIZE = "finalize_report"


def confirm_with_exact_hint(tool, args: dict, tool_context: ToolContext) -> dict | None:
    """before_tool_callback. Runs before ADK's own confirmation gate.

    ADK's gate (require_confirmation=True) shows only a generic hint. This builds the hint from
    the real arguments, so the approver sees the exact note and the exact alerts being cleared.
    A request that would be refused is refused here, with no approval card. On the resumed call
    (confirmation present) it steps aside and the gate decides.
    """
    if tool.name != FINALIZE or tool_context.tool_confirmation is not None:
        return None
    assessment = tool_context.state.get(_state.ASSESSMENT)
    check = check_clearance(assessment, args.get("cleared_alerts"))
    if not check["ok"]:
        return blocked_response(check)
    tool_context.request_confirmation(hint=build_hint(args, assessment))
    # The pause is not a tool result for the model to summarise.
    tool_context.actions.skip_summarization = True
    return {"status": "awaiting_approval", "finalized": False}


def map_rejection(tool, args: dict, tool_context: ToolContext, tool_response) -> dict | None:
    """after_tool_callback. ADK answers a rejected call with {'error': 'This tool call is
    rejected.'}. Turn that into a clear status. The tool body never ran, so nothing is finalized."""
    confirmation = tool_context.tool_confirmation
    if (tool.name == FINALIZE and confirmation is not None and not confirmation.confirmed
            and isinstance(tool_response, dict) and "error" in tool_response):
        return {"status": "rejected", "finalized": False}
    return None


class RateLimiter:
    """before_model_callback: keeps model calls under a requests-per-minute cap.

    Off unless KYC_MAX_RPM is set (the eval run sets it). Sleeps instead of failing.
    """

    def __init__(self, clock=time.monotonic, sleep=time.sleep):
        self._clock, self._sleep, self._lock = clock, sleep, threading.Lock()
        self._next = 0.0

    def __call__(self, callback_context, llm_request):
        rpm = float(os.environ.get("KYC_MAX_RPM") or 0)
        if rpm <= 0:
            return None
        gap = 60.0 / rpm
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + gap
        if wait:
            self._sleep(wait)
        return None
