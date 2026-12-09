"""Plain-words report sections, written by code from the assessment, so the LLM does not
paraphrase data ("null", "verified"). The LLM pastes these and writes only Policy and
Recommended actions."""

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


def alerts_section(alerts: list[dict]) -> str:
    return "\n".join(f"- {alert_text(a)}" for a in alerts) or "None."


def rating_section(result: dict) -> str:
    level = result["level"].upper()
    if result["open_alerts"]:
        n = len(result["open_alerts"])
        head = (f"Provisional rating: {level}. Not final: {n} open alert{'s' if n > 1 else ''} "
                "must be resolved by an analyst first. Status: pending_analyst_review.")
    else:
        head = f"Rating: {level}."
    reasons = [f"- {r}" for r in result["reasons"]] or ["- No sanctions, PEP, jurisdiction or shell findings."]
    return "\n".join([head, "Reasons:", *reasons, "Status: DRAFT."])


def build_sections(result: dict, root_company: dict, today: date) -> dict:
    return {
        "company": company_section(root_company, result["chain"]),
        "screening": screening_section(result["screened"], result["unscreened"]),
        "indicators": indicators_section(result["indicators"], today),
        "open_alerts": alerts_section(result["open_alerts"]),
        "rating": rating_section(result),
    }
