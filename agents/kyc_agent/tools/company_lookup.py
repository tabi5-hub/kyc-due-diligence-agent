"""Tool: find a company in the (mock) company registry."""

from google.adk.tools import ToolContext
from rapidfuzz import fuzz, process

from ._common import jurisdiction_risk, load_json, normalize_name
from ._state import record_company, record_not_found

# A fuzzy hit is accepted only if it is strong AND clearly better than the runner-up.
# Otherwise the caller gets suggestions and decides. 90 allows a typo or a dropped
# legal suffix; the 5-point gap stops "Windmere" picking one of two Windmere companies.
FUZZY_ACCEPT = 90
FUZZY_MIN_GAP = 5
SUGGEST_MIN = 60
SUGGEST_MAX = 3


def _profile(company: dict, match_type: str, score: float) -> dict:
    corporate = [
        {"name": o["name"], "reg_no": o["reg_no"], "pct": o["pct"]}
        for o in company["beneficial_owners"]
        if o["type"] == "company"
    ]
    return {
        "status": "found",
        "match_type": match_type,
        "match_score": round(score, 1),
        "company": company,
        "jurisdiction_risk": jurisdiction_risk(company["country"]),
        # Owners that are companies hide the real people. Look each one up in turn.
        "corporate_owners_to_look_up": corporate,
    }


def company_lookup(query: str, tool_context: ToolContext | None = None) -> dict:
    """Look up a company by registration number or by name.

    Tries an exact registration number, then an exact name (ignoring case, accents,
    punctuation and legal forms like Ltd), then a fuzzy name match.

    Args:
        query: A registration number such as "NRL-0100201", or a company name.

    Returns:
        A dict with a "status" field.
        - "found": has "company" (reg_no, name, country, incorporation_date, activity,
          employees, directors, beneficial_owners), "jurisdiction_risk" (None if the
          country is not high-risk), "match_type" ("reg_no", "name_exact" or "fuzzy") and
          "corporate_owners_to_look_up" (owners that are companies; look each one up
          by reg_no to see the people behind it).
        - "not_found": no confident match. "suggestions" lists close names (may be empty).
        - "invalid_input": the query was empty.
    """
    result = _lookup(query)
    if tool_context is not None:
        if result["status"] == "found":
            record_company(tool_context.state, result["company"])
        elif result["status"] == "not_found":
            record_not_found(tool_context.state, result["query"])
    return result


def _lookup(query: str) -> dict:
    query = (query or "").strip()
    if not query:
        return {"status": "invalid_input", "reason": "query is empty"}

    companies = load_json("companies.json")["companies"]

    wanted = query.casefold().replace(" ", "")
    for company in companies:
        if company["reg_no"].casefold() == wanted:
            return _profile(company, "reg_no", 100.0)

    normalized = normalize_name(query)
    for company in companies:
        if normalize_name(company["name"]) == normalized:
            return _profile(company, "name_exact", 100.0)

    choices = {c["reg_no"]: normalize_name(c["name"]) for c in companies}
    ranked = process.extract(normalized, choices, scorer=fuzz.WRatio, limit=SUGGEST_MAX + 1)
    by_reg = {c["reg_no"]: c for c in companies}
    best_score = ranked[0][1]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    if best_score >= FUZZY_ACCEPT and best_score - runner_up >= FUZZY_MIN_GAP:
        return _profile(by_reg[ranked[0][2]], "fuzzy", best_score)

    suggestions = [
        {"reg_no": reg, "name": by_reg[reg]["name"], "score": round(score, 1)}
        for _, score, reg in ranked[:SUGGEST_MAX]
        if score >= SUGGEST_MIN
    ]
    return {"status": "not_found", "query": query, "suggestions": suggestions}
