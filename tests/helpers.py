"""Test helpers: a fake ADK tool context and a loop that does what the agent is told to do."""

from datetime import date
from types import SimpleNamespace

from agents.kyc_agent.tools import assess_risk as assess_module
from agents.kyc_agent.tools.company_lookup import company_lookup
from agents.kyc_agent.tools.risk_rules import required_screenings
from agents.kyc_agent.tools.sanctions_check import sanctions_check

TODAY = date(2026, 12, 9)


def fake_context(state=None):
    return SimpleNamespace(state={} if state is None else state)


def gather(reg_no, ctx, max_depth=3):
    """Look up the company and every corporate owner, and screen every name."""
    todo, seen = [(reg_no, 1)], set()
    while todo:
        reg, depth = todo.pop(0)
        if reg in seen or depth > max_depth:
            continue
        seen.add(reg)
        company = company_lookup(reg, ctx)["company"]
        for name, kind, _ in required_screenings(company):
            sanctions_check(name, kind, ctx)
        todo += [(o["reg_no"], depth + 1) for o in company["beneficial_owners"]
                 if o["type"] == "company" and o["reg_no"]]


def full_assessment(reg_no, ctx=None, monkeypatch=None):
    ctx = ctx or fake_context()
    gather(reg_no, ctx)
    original = assess_module._today
    assess_module._today = lambda: TODAY
    try:
        return assess_module.assess_risk(reg_no, ctx), ctx
    finally:
        assess_module._today = original


class FakeToolContext:
    """Stands in for ADK's ToolContext: state, a confirmation slot and request_confirmation."""

    def __init__(self, state=None, confirmation=None):
        self.state = {} if state is None else state
        self.tool_confirmation = confirmation
        self.function_call_id = "fc-1"
        self.actions = SimpleNamespace(skip_summarization=False)
        self.requested = []

    def request_confirmation(self, *, hint=None, payload=None):
        self.requested.append({"hint": hint, "payload": payload})

    def resumed(self, confirmed):
        """The same call after the human clicked Approve (True) or Reject (False)."""
        from google.adk.tools.tool_confirmation import ToolConfirmation

        return FakeToolContext(self.state, ToolConfirmation(confirmed=confirmed))


async def simulate_call(tool, args, ctx):
    """What ADK does for one tool call: before-callback, confirmation gate, tool, after-callback.
    Mirrors flows/llm_flows/tools/_caller.py steps 2-5 using the real ADK gate function."""
    from google.adk.tools._confirmation_utils import apply_confirmation_gate

    from agents.kyc_agent.callbacks import confirm_with_exact_hint, map_rejection

    response = confirm_with_exact_hint(tool, args, ctx)
    if response is None:
        response = await apply_confirmation_gate(tool, args, ctx)
        if response is None:
            response = await tool.run_async(args=args, tool_context=ctx)
    return map_rejection(tool, args, ctx, response) or response
