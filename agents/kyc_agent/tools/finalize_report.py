"""Tool: finalize the report after a human approves it. Wrapped in
FunctionTool(..., require_confirmation=True) in agent.py, so ADK pauses until a person
clicks Approve; this body only runs after that.

The clearance check never trusts the model: it compares the model's list with the open alerts
that assess_risk stored in session state."""

from google.adk.tools import ToolContext

from . import _state
from .report import alert_text

SECTION_ORDER = [("Company", "company"), ("Screening", "screening"), ("Indicators", "indicators")]


def check_clearance(assessment: dict | None, cleared_alerts: list[str] | None) -> dict:
    """Compare the alerts the model says are cleared with the real open alerts.

    `assessment` is what assess_risk saved in state. Returns "ok" (true only if the assessment
    is complete, every id named is a real open alert, and every open alert is named),
    "reason", "unknown_ids", "uncleared" and "cleared" (alert dicts).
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


def blocked_response(check: dict) -> dict:
    if check["reason"] == "no_assessment":
        return {"status": "no_assessment", "finalized": False,
                "message": "Run assess_risk successfully before finalizing."}
    if check["reason"] == "invalid_cleared_alerts":
        return {"status": "invalid_cleared_alerts", "finalized": False,
                "unknown_ids": check["unknown_ids"],
                "message": "These ids are not open alerts: " + ", ".join(check["unknown_ids"])}
    return {"status": "blocked_open_alerts", "finalized": False,
            "open_alerts": [a["id"] for a in check["uncleared"]],
            "message": "Open alerts must each be cleared by the approver: "
                       + ", ".join(a["id"] for a in check["uncleared"])}


def build_hint(args: dict, assessment: dict | None) -> str:
    """The text on the approval card: exactly what will be finalized and with which note."""
    check = check_clearance(assessment, args.get("cleared_alerts"))
    note = (args.get("approver_note") or "").strip()
    cleared = "\n".join(f"  {alert_text(a)}" for a in check["cleared"]) or "  none"
    open_left = "\n".join(f"  {alert_text(a)}" for a in check["uncleared"]) or "  none"
    level = (assessment or {}).get("level", "n/a")
    lines = [
        "FINALIZE REPORT. Approve only if everything below is correct.",
        f"Rating: {str(level).upper()}",
        f'Approver note, exactly as it will be recorded: "{note}"' if note
        else "Approver note: (none)",
        f"Alerts you are clearing, exactly:\n{cleared}",
        f"Open alerts NOT cleared:\n{open_left}",
    ]
    if not check["ok"]:
        lines.append("BLOCKED: this request will be refused, nothing can be finalized.")
    return "\n".join(lines)


def finalize_report(
    approver_note: str,
    cleared_alerts: list[str] | None,
    policy_section: str,
    recommended_actions: str,
    tool_context: ToolContext,
) -> dict:
    """Finalize the due-diligence report. A human must approve this call first.

    Call it only after the human has told you in chat what they decide. Never call it on your
    own initiative and never invent an alert id: pass only ids the human named.

    Args:
        approver_note: The approver's note, word for word as they wrote it. Empty if none.
        cleared_alerts: Open alert ids (such as "A1") that the human explicitly cleared.
            Empty or None if they cleared none. Every open alert must be cleared or the
            report cannot be finalized.
        policy_section: The Policy section of the draft (citations as "title (doc_id)").
        recommended_actions: The Recommended actions section of the draft, with citations.

    Returns:
        A dict with "status": "final" (done, "report" has the text), "blocked_open_alerts",
        "invalid_cleared_alerts" or "no_assessment" (nothing finalized), or "rejected" (the
        approver said no; nothing finalized).
    """
    assessment = tool_context.state.get(_state.ASSESSMENT)
    check = check_clearance(assessment, cleared_alerts)  # again, never trust the caller
    if not check["ok"]:
        return blocked_response(check)

    sections = assessment["report_sections"]
    note = (approver_note or "").strip()
    parts = ["# KYC due-diligence report: FINAL"]
    for title, key in SECTION_ORDER:
        parts += [f"## {title}", sections[key]]
    parts += ["## Open alerts", sections["open_alerts"]]
    if check["cleared"]:
        parts.append("Cleared by the approver: " + ", ".join(a["id"] for a in check["cleared"]) + ".")
    parts += ["## Policy", policy_section.strip() or "None.",
              "## Rating", sections["rating"].replace("Status: DRAFT.", "Status: FINAL."),
              "## Recommended actions", recommended_actions.strip() or "None.",
              "## Approval", f"Approved. Approver note: {note or '(none)'}"]
    report = "\n\n".join(parts)
    tool_context.state[_state.FINAL] = {"root": assessment["root"], "level": assessment["level"]}
    return {"status": "final", "finalized": True, "level": assessment["level"],
            "cleared_alerts": [a["id"] for a in check["cleared"]], "approver_note": note,
            "report": report}
