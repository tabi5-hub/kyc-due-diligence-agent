"""What the tools remember in session state, so later steps do not depend on the LLM.

`company_lookup` and `sanctions_check` write here (when ADK gives them a tool_context).
`assess_risk` reads from here. The model never passes facts or screening results around, so it
cannot change them. Values are plain JSON types because ADK sessions are serialised.
"""

from typing import Any

from ._common import normalize_name

# Everything about one company is keyed by its reg_no, so two companies in one session never mix.
LOOKUPS = "kyc_lookups"  # reg_no -> company profile
NOT_FOUND = "kyc_not_found"  # list of lookup queries that found nothing
ASSESSMENTS = "kyc_assessments"  # reg_no -> what assess_risk found; read by finalize_report
FINALS = "kyc_finals"  # reg_no -> set when that company's report is finalized
# Two kinds of fact are about a NAME or a DOCUMENT, not about one company, so they are shared:
SCREENINGS = "kyc_screenings"  # "type|normalised name" -> screening summary (same name, same result)
RETRIEVED = "kyc_retrieved"  # doc_id -> title, every policy document a search returned


def screening_key(name: str, entity_type: str) -> str:
    return f"{entity_type}|{normalize_name(name)}"


def _update(state: Any, key: str, update) -> None:
    # Copy, change, assign back: ADK tracks changes to state by assignment.
    value = update(state.get(key) or ({} if key != NOT_FOUND else []))
    state[key] = value


def record_retrieved(state: Any, results: list[dict]) -> None:
    """Remember which policy documents a search actually returned (for citation checks)."""
    _update(state, RETRIEVED, lambda d: {**d, **{r["doc_id"]: r["title"] for r in results}})


def save_assessment(state: Any, reg_no: str, assessment: dict) -> None:
    _update(state, ASSESSMENTS, lambda d: {**d, reg_no: assessment})


def get_assessment(state: Any, reg_no: str) -> dict | None:
    return (state.get(ASSESSMENTS) or {}).get((reg_no or "").strip())


def record_company(state: Any, company: dict) -> None:
    _update(state, LOOKUPS, lambda d: {**d, company["reg_no"]: company})


def record_not_found(state: Any, query: str) -> None:
    forms = {query.strip().casefold().replace(" ", ""), normalize_name(query)}
    _update(state, NOT_FOUND, lambda items: sorted(set(items) | forms))


def record_screening(state: Any, name: str, entity_type: str, result: dict) -> None:
    summary = {
        "name": name,
        "entity_type": entity_type,
        "decision": result["decision"],
        "matches": result["matches"][:3],
    }
    _update(state, SCREENINGS, lambda d: {**d, screening_key(name, entity_type): summary})
