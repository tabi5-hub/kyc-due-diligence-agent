"""Tool: finalize the report after a human approves it. Wrapped in
FunctionTool(..., require_confirmation=True) in agent.py, so ADK pauses until a person
clicks Approve; this body only runs after that.

Two checks never trust the model, and run both before the approval card and again in the body:
  1. check_clearance: the model's `cleared_alerts` against the open alerts that assess_risk
     stored for THIS company (keyed by reg_no).
  2. check_citations: every document cited in the policy and actions text against the documents
     bank_policy_search actually returned (stored in state), and every action must cite one."""

import re

from google.adk.tools import ToolContext

from . import _state
from .report import (alert_text, alerts_section, final_rating_section, mark_done_actions,
                     names_text)

SECTION_ORDER = [("Company", "company"), ("Screening", "screening"), ("Indicators", "indicators")]
DOC_ID = re.compile(r"[\w\-]+\.md\b")
NO_ACTIONS = "None: no policy text was retrieved."


def check_clearance(assessment: dict | None, cleared_alerts: list[str] | None) -> dict:
    """Compare the alerts the model says are cleared with the real open alerts.

    `assessment` is what assess_risk saved in state for this company. Returns "ok" (true only
    if the assessment exists, every id named is a real open alert, and every open alert is
    named), "reason", "unknown_ids", "uncleared" and "cleared" (alert dicts).
    """
    if not assessment or assessment.get("status") not in ("ok", "pending_analyst_review"):
        return {"ok": False, "reason": "no_assessment", "unknown_ids": [], "uncleared": [],
                "cleared": []}
    named = {str(i).strip().upper() for i in (cleared_alerts or []) if str(i).strip()}
    open_alerts = assessment["open_alerts"]
    real = {a["id"] for a in open_alerts}
    unknown = sorted(named - real)
    uncleared = [a for a in open_alerts if a["id"] not in named]
    cleared = [a for a in open_alerts if a["id"] in named]
    reason = "invalid_cleared_alerts" if unknown else "blocked_open_alerts" if uncleared else None
    return {"ok": reason is None, "reason": reason, "unknown_ids": unknown,
            "uncleared": uncleared, "cleared": cleared}


def distinct_reviewers(names: list[str] | None) -> list[str]:
    """Reviewer names with blanks removed and duplicates dropped ("Ana" and " ana " are one)."""
    seen, out = set(), []
    for name in names or []:
        clean = " ".join(str(name).split())
        if clean and clean.casefold() not in seen:
            seen.add(clean.casefold())
            out.append(clean)
    return out


def check_reviewers(cleared: list[dict], reviewers: list[str] | None) -> dict:
    """Four-eyes rule. Clearing a possible-match alert needs two different named reviewers
    (the Sanctions Screening Policy: "Discounting a match needs a second reviewer").
    The names are typed in chat and are NOT authenticated: this demo has no login."""
    names = distinct_reviewers(reviewers)
    needed = any(a["kind"] == "possible_match" for a in cleared)
    return {"ok": not needed or len(names) >= 2, "needed": needed, "names": names}


def check_citations(policy_section: str | None, recommended_actions: str | None,
                    retrieved: dict | list | set) -> dict:
    """Every cited document must have been retrieved, and every action must cite one.

    A citation is a document file name such as policy-aml-ctf.md. `retrieved` holds the doc ids
    a policy search returned. Also used by the eval metric, so both judge the same way.
    """
    known = set(retrieved or [])
    cited = set(DOC_ID.findall(policy_section or "")) | set(DOC_ID.findall(recommended_actions or ""))
    unknown = sorted(cited - known)
    # Lines with no letters or digits (markdown rules such as "***" or "---") are not actions.
    lines = [ln.strip() for ln in (recommended_actions or "").splitlines()
             if re.search(r"[^\W_]", ln)]
    actions = [ln for ln in lines if ln.rstrip(".").casefold() not in ("none", NO_ACTIONS.rstrip(".").casefold())]
    uncited = [ln for ln in actions if not any(d in ln for d in known)]
    return {"ok": not unknown and not uncited, "unknown": unknown, "uncited_actions": uncited,
            "cited": sorted(cited & known)}


def blocked_response(check: dict) -> dict:
    if check["reason"] == "no_assessment":
        return {"status": "no_assessment", "finalized": False,
                "message": "Run assess_risk for this reg_no before finalizing."}
    if check["reason"] == "invalid_cleared_alerts":
        return {"status": "invalid_cleared_alerts", "finalized": False,
                "unknown_ids": check["unknown_ids"],
                "message": "These ids are not open alerts: " + ", ".join(check["unknown_ids"])}
    return {"status": "blocked_open_alerts", "finalized": False,
            "open_alerts": [a["id"] for a in check["uncleared"]],
            "message": "Open alerts must each be cleared by the approver: "
                       + ", ".join(a["id"] for a in check["uncleared"])}


def second_review_pending(review: dict) -> dict:
    have = ", ".join(review["names"]) or "none"
    return {"status": "pending_second_review", "finalized": False, "reviewers": review["names"],
            "message": "Clearing a possible-match alert needs two different named reviewers. "
                       f"Reviewers given: {have}. Ask for a second, different reviewer."}


def citations_blocked(cites: dict) -> dict:
    return {"status": "invalid_citations", "finalized": False,
            "unknown_citations": cites["unknown"], "uncited_actions": cites["uncited_actions"],
            "message": "Cited documents must have been retrieved, and each action needs one."}


def precheck(args: dict, state) -> dict | None:
    """The blocked response if this request must be refused, else None."""
    assessment = _state.get_assessment(state, args.get("reg_no", ""))
    check = check_clearance(assessment, args.get("cleared_alerts"))
    if not check["ok"]:
        return blocked_response(check)
    review = check_reviewers(check["cleared"], args.get("reviewers"))
    if not review["ok"]:
        return second_review_pending(review)
    cites = check_citations(args.get("policy_section"), args.get("recommended_actions"),
                            state.get(_state.RETRIEVED) or {})
    if not cites["ok"]:
        return citations_blocked(cites)
    return None


def build_hint(args: dict, state) -> str:
    """The text on the approval card: exactly what will be finalized and with which note."""
    assessment = _state.get_assessment(state, args.get("reg_no", ""))
    check = check_clearance(assessment, args.get("cleared_alerts"))
    review = check_reviewers(check["cleared"], args.get("reviewers"))
    cites = check_citations(args.get("policy_section"), args.get("recommended_actions"),
                            state.get(_state.RETRIEVED) or {})
    note = (args.get("approver_note") or "").strip()
    cleared = "\n".join(f"  {alert_text(a)}" for a in check["cleared"]) or "  none"
    open_left = "\n".join(f"  {alert_text(a)}" for a in check["uncleared"]) or "  none"
    level = (assessment or {}).get("level", "n/a")
    lines = [
        f"FINALIZE REPORT for {args.get('reg_no', '')}. Approve only if everything below is correct.",
        f"Rating: {str(level).upper()}",
        f'Approver note, exactly as it will be recorded: "{note}"' if note
        else "Approver note: (none)",
        f"Alerts you are clearing, exactly:\n{cleared}",
        f"Open alerts NOT cleared:\n{open_left}",
        "Reviewers (two different names needed to clear a possible match): "
        + (", ".join(review["names"]) or "none"),
        "Reviewer names are typed in chat, not authenticated.",
        "Policy documents cited: " + (", ".join(cites["cited"]) or "none"),
    ]
    if cites["unknown"]:
        lines.append("Cited but never retrieved: " + ", ".join(cites["unknown"]))
    if cites["uncited_actions"]:
        lines.append("Actions with no retrieved citation: " + " | ".join(cites["uncited_actions"]))
    if not check["ok"] or not review["ok"] or not cites["ok"]:
        lines.append("BLOCKED: this request will be refused, nothing can be finalized.")
    return "\n".join(lines)


def finalize_report(
    reg_no: str,
    approver_note: str,
    cleared_alerts: list[str] | None,
    reviewers: list[str] | None,
    policy_section: str,
    recommended_actions: str,
    tool_context: ToolContext,
) -> dict:
    """Finalize the due-diligence report. A human must approve this call first.

    Call it only after the human has told you in chat what they decide. Never call it on your
    own initiative and never invent an alert id: pass only ids the human named.

    Args:
        reg_no: Registration number of the company whose report is being finalized.
        approver_note: The approver's note, word for word as they wrote it. Empty if none.
        cleared_alerts: Open alert ids (such as "A1") that the human explicitly cleared.
            Empty or None if they cleared none. Every open alert must be cleared or the
            report cannot be finalized.
        reviewers: The reviewer names the human typed, word for word (never invent a name).
            Clearing a possible-match alert needs two different names. Empty if none given.
        policy_section: The Policy section of the draft. Cite only documents a policy search
            returned, as "title (doc_id)".
        recommended_actions: The Recommended actions section of the draft. Every action must
            cite a retrieved doc_id, or write "None: no policy text was retrieved."

    Returns:
        A dict with "status": "final" (done, "report" has the text), "blocked_open_alerts",
        "invalid_cleared_alerts", "pending_second_review" (a possible-match alert needs two different
        reviewers), "invalid_citations" or "no_assessment" (nothing finalized), or
        "rejected" (the approver said no; nothing finalized).
    """
    args = {"reg_no": reg_no, "cleared_alerts": cleared_alerts, "reviewers": reviewers,
            "policy_section": policy_section, "recommended_actions": recommended_actions}
    refused = precheck(args, tool_context.state)  # again, never trust the caller
    if refused:
        return refused

    assessment = _state.get_assessment(tool_context.state, reg_no)
    check = check_clearance(assessment, cleared_alerts)
    review = check_reviewers(check["cleared"], reviewers)
    sections = assessment["report_sections"]
    note = (approver_note or "").strip()
    # Who cleared what: a possible match was cleared by both reviewers, other alerts by the approver.
    cleared_by = {a["id"]: (review["names"] if a["kind"] == "possible_match" else [])
                  for a in check["cleared"]}
    parts = ["# KYC due-diligence report: FINAL"]
    for title, key in SECTION_ORDER:
        parts += [f"## {title}", sections[key]]
    parts += ["## Alerts", alerts_section(assessment["open_alerts"], cleared_by),
              "## Policy", policy_section.strip() or "None.",
              "## Rating", final_rating_section(assessment["level"], assessment["reasons"],
                                                 check["cleared"], cleared_by, note),
              "## Recommended actions",
              mark_done_actions(recommended_actions.strip(), check["cleared"], cleared_by) or "None.",
              "## Approval", "Approved." + (f" Reviewers: {names_text(review['names'])}."
                                            if review["names"] else "")]
    report = "\n\n".join(parts)
    finals = dict(tool_context.state.get(_state.FINALS) or {})
    finals[reg_no.strip()] = {"level": assessment["level"], "note": note,
                       "reviewers": review["names"]}
    tool_context.state[_state.FINALS] = finals
    return {"status": "final", "finalized": True, "reg_no": reg_no.strip(),
            "level": assessment["level"],
            "cleared_alerts": [a["id"] for a in check["cleared"]], "approver_note": note,
            "reviewers": review["names"],
            "report": report}
