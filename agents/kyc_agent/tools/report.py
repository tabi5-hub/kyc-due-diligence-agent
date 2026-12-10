"""Plain-words report sections, written by code from the assessment, so the LLM does not
paraphrase data ("null", "verified"). The LLM pastes these and writes only Policy and
Recommended actions."""

import re
from datetime import date

LIMITATION = (
    "Names were screened only against the bank's mock sanctions and PEP lists. "
    "The identity of directors and owners was not verified."
)
_SHELL_TEXT = {
    "no_employees": "no employees",
    "nominee_directors": "nominee directors",
    "recent_incorporation": "incorporated less than a year ago",
    "untraceable_owner": "a corporate owner with no registration number",
}


def _decision_text(row: dict) -> str:
    if row["decision"] == "clear":
        return "no match"
    best = row["matches"][0]
    where = "sanctions list" if best["list"] == "sanctions" else "PEP list"
    if row["decision"] == "match":
        return f"MATCH on the {where}: {best['matched_name']} ({best['id']}), score {best['score']}"
    return (f"POSSIBLE MATCH, needs analyst review: {best['matched_name']} "
            f"({where} {best['id']}), score {best['score']}")


def company_section(company: dict, chain: list[dict]) -> str:
    owners = ", ".join(f"{o['name']} {o['pct']}%" for o in company["beneficial_owners"])
    directors = ", ".join(d["name"] for d in company["directors"])
    lines = [
        f"{company['name']} (reg no {company['reg_no']}), {company['country']}.",
        f"Incorporated {company['incorporation_date']}. Activity: {company['activity']}. "
        f"Employees: {company['employees']}.",
        f"Directors: {directors}.",
        f"Beneficial owners: {owners}.",
    ]
    if len(chain) > 1:
        lines.append("Ownership chain checked: " + "; ".join(
            f"level {c['depth']}: {c['name']} ({c['reg_no']})" for c in chain) + ".")
    return "\n".join(lines)


def screening_section(screened: list[dict], unscreened: list[dict] | None = None) -> str:
    lines = [f"- {r['name']} ({r['role']}, {r['company']}): {_decision_text(r)}" for r in screened]
    lines += [f"- {u['name']} ({u['role']}, {u['company']}): NOT SCREENED" for u in unscreened or []]
    return "\n".join(lines + ["", LIMITATION])


def indicators_section(indicators: list[dict], today: date) -> str:
    lines = []
    for item in indicators:
        if item["kind"] == "jurisdiction":
            reasons = "; ".join(item["risk"]["reasons"]).lower()
            lines.append(f"- {item['company']} is in a {item['risk']['risk_level'].replace('_', '-')} "
                         f"risk jurisdiction ({reasons}).")
        else:
            text = ", ".join(_SHELL_TEXT[f] for f in item["found"])
            label = "Shell company indicators" if item["suspected"] else "Single indicator, not a shell pattern"
            lines.append(f"- {item['company']}: {label}: {text}.")
    return "\n".join(lines) or "None found."


def alert_text(a: dict) -> str:
    """One alert in plain words (also used in the approval hint)."""
    if a["kind"] == "possible_match":
        return (f"{a['id']}: '{a['name']}' ({a['role']}, {a['company']}) is a possible match for "
                f"'{a['matched_name']}' ({a['matched_list']} list {a['matched_id']}), score "
                f"{a['score']}. " + "; ".join(a["facts"]) + ". An analyst must decide whether this "
                "is the same party.")
    if a["kind"] == "not_screened":
        return (f"{a['id']}: not screened: {a['name']} ({a['role']}, {a['company']}). It must be "
                f"screened as {a['entity_type']} before the rating can be final.")
    if a["kind"] == "not_looked_up":
        return (f"{a['id']}: not looked up: {a['name']} ({a['reg_no']}). Its owners were not "
                "checked.")
    if a["kind"] == "owner_not_in_registry":
        return (f"{a['id']}: owner '{a['name']}' ({a['reg_no']}) is not in the registry, so its "
                "owners could not be checked.")
    return (f"{a['id']}: owner '{a['name']}' ({a['reg_no']}) is beyond the 3 levels checked, so "
            "its owners were not screened.")


def names_text(names: list[str]) -> str:
    """["Ana", "Marko"] -> "Ana and Marko"; three or more -> "A, B and C"."""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 2 else names)


def alerts_section(alerts: list[dict], cleared_by: dict[str, list[str]] | None = None) -> str:
    """Every alert with its state: [open], or [cleared by ...] once the approver cleared it."""
    if not alerts:
        return "None."
    lines = []
    for a in alerts:
        if cleared_by is None or a["id"] not in cleared_by:
            state = "open"
        else:
            who = cleared_by[a["id"]]
            state = f"cleared by {names_text(who)}" if who else "cleared by the approver"
        lines.append(f"- [{state}] {alert_text(a)}")
    return "\n".join(lines)


def _reasons(result_reasons: list[str]) -> list[str]:
    return [f"- {r}" for r in result_reasons] or ["- No sanctions, PEP, jurisdiction or shell findings."]


def rating_section(result: dict) -> str:
    """The DRAFT rating. The status is on its own line, after a blank line, so markdown does not
    fold it into the last reasons bullet."""
    level = result["level"].upper()
    if result["open_alerts"]:
        n = len(result["open_alerts"])
        head = (f"Provisional rating: {level}. Not final: {n} open alert{'s' if n > 1 else ''} "
                "must be cleared or resolved first.")
        status = "Status: DRAFT (pending_analyst_review)"
    else:
        head, status = f"Rating: {level}.", "Status: DRAFT"
    return "\n".join([head, "", "Reasons:", *_reasons(result["reasons"]), "", status])


def final_rating_section(level: str, reasons: list[str], cleared: list[dict],
                         cleared_by: dict[str, list[str]], note: str) -> str:
    """The FINAL rating: no 'provisional', the cleared alerts with who cleared them, the approver
    note, and the status once, on its own line."""
    lines = [f"Final rating: {level.upper()}.", "", "Reasons:", *_reasons(reasons)]
    if cleared:
        lines += ["", "Cleared alerts:"]
        for a in cleared:
            who = cleared_by.get(a["id"]) or []
            lines.append(f"- {a['id']}: cleared by {names_text(who) if who else 'the approver'}")
    lines += ["", f"Approver note: {note or '(none)'}", "", "Status: FINAL"]
    return "\n".join(lines)


_DONE = re.compile(r"second reviewer|discount|resolve the (possible )?(match|alert)|analyst (must )?"
                   r"(review|decide)", re.I)
_MOOT = re.compile(r"while (the|an?) .{0,40}alert.{0,20} (is|remains) open|until the alert is", re.I)


def mark_done_actions(actions: str, cleared: list[dict], cleared_by: dict[str, list[str]]) -> str:
    """In the FINAL report, a recommended action the approval has already carried out is marked
    done, not left as a to-do. Only when a possible-match alert was cleared by named reviewers:
    "discount with a second reviewer" is then done, and "do not proceed while the alert is open"
    no longer applies. Other actions (for example record keeping) stay as written."""
    matches = [a for a in cleared if a["kind"] == "possible_match"]
    if not matches:
        return actions
    ids = ", ".join(a["id"] for a in matches)
    who = names_text(sorted({n for a in matches for n in cleared_by.get(a["id"], [])}))
    done_tag = f"[done: {ids} cleared" + (f" by {who}" if who else "") + "]"
    moot_tag = f"[no longer applies: {ids} cleared]"
    items: list[list[str]] = []
    for line in actions.splitlines():
        if line.strip().startswith(("-", "*")) or not items:
            items.append([line])
        else:
            items[-1].append(line)  # a wrapped continuation of the previous bullet
    out = []
    for item in items:
        text = " ".join(x.strip() for x in item)
        marker = done_tag if _DONE.search(text) else moot_tag if _MOOT.search(text) else None
        if marker and text.lstrip().startswith(("-", "*")):
            lead = text.lstrip()[0]
            text = f"{lead} {marker} {text.lstrip()[1:].strip()}"
        out.append(text if marker else "\n".join(item))
    return "\n".join(out)


def decision_prompt(result: dict) -> str:
    """The closing question, written by code. No angle brackets: markdown would hide them."""
    alerts = result["open_alerts"]
    if not alerts:
        return "Reply with your decision: approve (you can add a note), or reject."
    text = ("Reply with your decision: reject, or approve and clear every open alert by its id, "
            "for example: approve and clear A1, note: checked the registry extract.")
    if any(a["kind"] == "possible_match" for a in alerts):
        text += (" Clearing a possible-match alert needs two different named reviewers, for "
                 "example: approve and clear A1, reviewers: Ana, Marko, note: checked the "
                 "registry extract.")
    return text


def build_sections(result: dict, root_company: dict, today: date) -> dict:
    return {
        "company": company_section(root_company, result["chain"]),
        "screening": screening_section(result["screened"], result["unscreened"]),
        "indicators": indicators_section(result["indicators"], today),
        "alerts": alerts_section(result["open_alerts"]),
        "rating": rating_section(result),
        "decision_prompt": decision_prompt(result),
    }
