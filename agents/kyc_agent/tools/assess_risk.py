"""Tool: deterministic risk assessment of a company from what the other tools recorded."""

from datetime import date

from google.adk.tools import ToolContext

from . import _state
from .report import build_sections
from .risk_rules import assess


def _today() -> date:
    return date.today()


def assess_risk(reg_no: str, tool_context: ToolContext) -> dict:
    """Assess the risk of a company. The rules are fixed code; you never choose the level.

    Call it after you have looked up the company, looked up every corporate owner up the
    chain, and screened every name with sanctions_check. It reads those results itself, works
    out which names must be screened, and raises an open alert for every one that was not.

    Args:
        reg_no: Registration number of the company being assessed (from company_lookup).

    Returns:
        A dict with "status":
        - "ok" or "pending_analyst_review": "level" (low, medium, high), "provisional"
          (true when alerts are open), "reasons", "open_alerts", "missing" (company_lookup and
          sanctions_check calls still to make: do them and call assess_risk again), "policy_queries"
          (the ONLY policy searches to run; none means run none) and "report_sections" (company,
          screening, indicators, alerts, rating, decision_prompt: paste these verbatim). With open alerts the rating is not final.
        - "unknown_company": reg_no was never looked up.
    """
    state = tool_context.state
    result = assess(
        (reg_no or "").strip(),
        dict(state.get(_state.LOOKUPS) or {}),
        dict(state.get(_state.SCREENINGS) or {}),
        set(state.get(_state.NOT_FOUND) or []),
        _today(),
    )
    if result["status"] in ("ok", "pending_analyst_review"):
        companies = state.get(_state.LOOKUPS)
        result["report_sections"] = build_sections(result, companies[result["root"]], _today())
        # finalize_report reads this (keyed by reg_no), never anything the model sends.
        _state.save_assessment(state, result["root"], {
            "root": result["root"], "status": result["status"], "level": result["level"],
            "open_alerts": result["open_alerts"], "reasons": result["reasons"],
            "report_sections": result["report_sections"],
        })
    return result
