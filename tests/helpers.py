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
