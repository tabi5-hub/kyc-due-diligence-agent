"""Tool: screen a person or company name against the (mock) sanctions and PEP lists."""

from typing import Literal

from google.adk.tools import ToolContext
from rapidfuzz import fuzz

from ._common import load_json, normalize_name
from ._state import record_screening

# Thresholds on rapidfuzz token_sort_ratio (0-100) of normalised names:
#
# MATCH_THRESHOLD = 92: the names are the same apart from a typo, a transliteration
#   difference or word order. At this level a reviewer would almost never say "different".
#   Raising it risks missing real hits, which is the costly error in screening.
# REVIEW_THRESHOLD = 80: similar enough that a human must look (shared words, one-word
#   differences such as "Orlake Marine" vs "Orlak Maritime", about 89). Below 80 the shared
#   part is mostly noise. Lowering it floods reviewers with false positives.
# token_sort_ratio ignores word order but does punish extra or missing words, so
#   "Korvath" alone does not match "Anselm Korvath".
MATCH_THRESHOLD = 92.0
REVIEW_THRESHOLD = 80.0

_TYPES = {"person": "persons", "entity": "entities", "company": "entities"}


def _decision(score: float) -> str:
    if score >= MATCH_THRESHOLD:
        return "match"
    if score >= REVIEW_THRESHOLD:
        return "possible_match_review"
    return "clear"


def _best_name(query: str, record: dict) -> tuple[float, str, str]:
    """Best score over the record's name and aliases: (score, name used, "name"|"alias")."""
    best = (0.0, record["name"], "name")
    for label, candidate in [("name", record["name"])] + [("alias", a) for a in record["aliases"]]:
        score = fuzz.token_sort_ratio(query, normalize_name(candidate))
        if score > best[0]:
            best = (score, candidate, label)
    return best


def sanctions_check(
    name: str,
    entity_type: Literal["person", "entity"],
    tool_context: ToolContext | None = None,
) -> dict:
    """Screen one name against the sanctions list and the PEP list.

    Checks the name and every alias with fuzzy matching. The PEP list holds people only,
    so it is searched only for entity_type "person". Screen one name per call: every
    director, every beneficial owner, and the company itself. A company owner must also
    be looked up with company_lookup and its owners screened in turn.

    Args:
        name: The person or company name to screen.
        entity_type: "person" or "entity" (a company or other organisation).

    Returns:
        A dict with "status" "ok" and:
        - "decision": "match" (score >= 92, treat as a hit), "possible_match_review"
          (80 to 91.99, a human must compare details) or "clear" (nothing at 80 or above).
        - "matches": hits at 80 or above, best first. Each has "list" ("sanctions" or
          "pep"), "id", "matched_name", "matched_on" ("name" or "alias"), "score",
          "decision" and "details" (country, date of birth, registration number,
          programme or position) so a reviewer can tell a true hit from a look-alike.
        Or "status" "invalid_input" if name is empty or entity_type is unknown.
    """
    result = _screen(name, entity_type)
    if tool_context is not None and result["status"] == "ok":
        record_screening(tool_context.state, result["name"], entity_type, result)
    return result


def _screen(name: str, entity_type: str) -> dict:
    name = (name or "").strip()
    if not name or entity_type not in _TYPES:
        return {"status": "invalid_input", "reason": "need a name and entity_type person|entity"}

    query = normalize_name(name)
    sources = [("sanctions", load_json("sanctions.json")[_TYPES[entity_type]])]
    if entity_type == "person":
        sources.append(("pep", load_json("pep.json")["persons"]))

    matches = []
    for list_name, records in sources:
        for record in records:
            score, matched_name, matched_on = _best_name(query, record)
            if score < REVIEW_THRESHOLD:
                continue
            details = {
                k: record[k]
                for k in ("country", "nationality", "dob", "reg_no", "programme", "position",
                          "status", "reason")
                if record.get(k) is not None
            }
            matches.append({
                "list": list_name,
                "id": record["id"],
                "matched_name": matched_name,
                "matched_on": matched_on,
                "score": round(score, 1),
                "decision": _decision(score),
                "details": details,
            })
    matches.sort(key=lambda m: m["score"], reverse=True)
    decision = _decision(matches[0]["score"]) if matches else "clear"
    return {"status": "ok", "name": name, "entity_type": entity_type,
            "decision": decision, "matches": matches}
