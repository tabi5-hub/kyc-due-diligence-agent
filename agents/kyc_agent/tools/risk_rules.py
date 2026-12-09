"""Deterministic risk rules. Pure functions: no LLM, no state, no network.

Rules (the LLM never picks the level):
  sanctions match anywhere in the ownership chain      -> high
  PEP match                                            -> high (the bank's PEP procedure rates
                                                          a PEP customer high risk)
  company in a "very_high" jurisdiction                -> high
  company in a "high" jurisdiction                     -> at least medium
  shell suspected (2 or more shell indicators)         -> at least medium; high if the company
                                                          is also in a high-risk jurisdiction
                                                          or has an untraceable corporate owner
  untraceable corporate owner (no reg no)              -> at least medium
  possible_match_review                                -> OPEN ALERT. It blocks a final rating:
                                                          status "pending_analyst_review", and
                                                          the level is only provisional.
  owner company not in registry / chain deeper than 3  -> OPEN ALERT
  a name the code expects to be screened but was not   -> OPEN ALERT "not screened: X"
  a corporate owner that was never looked up           -> OPEN ALERT "not looked up: X"
  nothing triggered                                    -> low
Shell indicators: no employees, nominee directors, incorporated under 365 days ago, untraceable
corporate owner. One alone (a holding company with no staff) is not a shell.
"""

from datetime import date

from ._common import LEGAL_SUFFIXES, jurisdiction_risk
from ._state import screening_key

MAX_DEPTH = 3
RECENT_DAYS = 365
LEVELS = ["low", "medium", "high"]

POLICY_QUERIES = {
    "sanctions": "sanctions screening match: what to do with a sanctioned customer or owner",
    "pep": "politically exposed person due diligence approval and source of wealth",
    "high_risk_country": "high-risk countries enhanced due diligence",
    "shell": "customer whose beneficial owner cannot be identified, shell company",
    "alert_review": "sanctions screening possible match review and false positive handling",
}


def _raise(level: str, minimum: str) -> str:
    return max(level, minimum, key=LEVELS.index)


def is_company_name(name: str) -> bool:
    """True if the last word is a legal form (Ltd, SA...). Used for nominee corporate directors."""
    words = name.casefold().replace(".", " ").split()
    return bool(words) and words[-1] in LEGAL_SUFFIXES


def required_screenings(company: dict) -> list[tuple[str, str, str]]:
    """(name, entity_type, role) that must be screened for one company."""
    items = [(company["name"], "entity", "the company")]
    for d in company["directors"]:
        kind = "entity" if is_company_name(d["name"]) else "person"
        items.append((d["name"], kind, "director"))
    for o in company["beneficial_owners"]:
        kind = "person" if o["type"] == "person" else "entity"
        items.append((o["name"], kind, "beneficial owner"))
    return items


def collect_chain(root: str, companies: dict, not_found: set[str]) -> dict:
    """Walk owners that are companies, up to MAX_DEPTH levels. Returns the chain and gaps."""
    chain, order = {}, []
    missing_lookups, not_in_registry, too_deep = [], [], []

    def walk(reg: str, depth: int, via: str | None) -> None:
        if reg in chain:
            return
        chain[reg] = {"company": companies[reg], "depth": depth, "via": via}
        order.append(reg)
        for owner in companies[reg]["beneficial_owners"]:
            if owner["type"] != "company" or not owner["reg_no"]:
                continue
            child = owner["reg_no"]
            if child in companies:
                if depth >= MAX_DEPTH:
                    too_deep.append(owner)
                else:
                    walk(child, depth + 1, companies[reg]["name"])
            elif child.casefold() in not_found:
                not_in_registry.append(owner)
            else:
                missing_lookups.append(owner)

    walk(root, 1, None)
    return {"chain": chain, "order": order, "missing_lookups": missing_lookups,
            "not_in_registry": not_in_registry, "too_deep": too_deep}


def shell_indicators(company: dict, today: date) -> list[str]:
    found = []
    if company["employees"] == 0:
        found.append("no_employees")
    if any(d.get("nominee") for d in company["directors"]):
        found.append("nominee_directors")
    incorporated = date.fromisoformat(company["incorporation_date"])
    if (today - incorporated).days < RECENT_DAYS:
        found.append("recent_incorporation")
    if any(o["type"] == "company" and not o["reg_no"] for o in company["beneficial_owners"]):
        found.append("untraceable_owner")
    return found


def _compare_facts(match: dict, entity_type: str, company: dict, person: dict | None) -> list[str]:
    """Plain facts a reviewer can compare. No judgement: the analyst decides."""
    d = match["details"]
    facts = []
    if entity_type == "entity":
        facts.append(f"country in file: {company['country']}, listed country: {d.get('country', 'n/a')}")
        facts.append(f"reg no in file: {company['reg_no']}, listed reg no: {d.get('reg_no', 'n/a')}")
    elif person:
        facts.append(f"date of birth in file: {person.get('dob') or 'n/a'}, listed: {d.get('dob', 'n/a')}")
        facts.append(
            f"nationality in file: {person.get('nationality') or 'n/a'}, "
            f"listed: {d.get('nationality') or d.get('country', 'n/a')}"
        )
    return facts


def assess(root: str, companies: dict, screenings: dict, not_found: set[str], today: date) -> dict:
    """The whole assessment. `companies`, `screenings` and `not_found` come from session state."""
    if root not in companies:
        return {"status": "unknown_company", "root": root}
    walked = collect_chain(root, companies, not_found)

    # 1. Coverage. The code works out which names must be screened (the company, its directors,
    #    its beneficial owners, and the same for every corporate owner up the chain, to depth 3)
    #    and compares them with what was actually screened. A gap is an open alert, not a guess.
    unscreened, rows = [], []
    for reg in walked["order"]:
        company = walked["chain"][reg]["company"]
        for name, kind, role in required_screenings(company):
            summary = screenings.get(screening_key(name, kind))
            if summary is None:
                # One alert per name, even if the person is both director and owner.
                if not any(u["name"] == name and u["entity_type"] == kind for u in unscreened):
                    unscreened.append({"name": name, "entity_type": kind, "role": role,
                                       "company": company["name"]})
                continue
            person = None
            if kind == "person":
                pool = company["directors"] + [o for o in company["beneficial_owners"]]
                person = next((p for p in pool if p["name"] == name), None)
            rows.append({"name": name, "entity_type": kind, "role": role,
                         "company": company["name"], "summary": summary, "person": person,
                         "reg_no": reg})

    # 2. Findings.
    level, reasons, topics = "low", [], []
    hits, alerts, indicators = [], [], []

    def topic(name: str) -> None:
        if name not in topics:
            topics.append(name)

    for row in rows:
        matches = row["summary"]["matches"]
        full = [m for m in matches if m["decision"] == "match"]
        review = [m for m in matches if m["decision"] == "possible_match_review"]
        for m in full:
            hits.append({**m, "name": row["name"], "role": row["role"], "company": row["company"]})
            kind = "sanctions" if m["list"] == "sanctions" else "pep"
            level = _raise(level, "high")
            what = "on the sanctions list" if kind == "sanctions" else "a politically exposed person"
            reasons.append(f"{row['name']} ({row['role']} of {row['company']}) matches {m['id']}: {what}.")
            topic(kind)
        if review and not full:
            m = review[0]
            alerts.append({
                "kind": "possible_match", "name": row["name"],
                "role": row["role"], "company": row["company"], "matched_name": m["matched_name"],
                "matched_list": m["list"], "matched_id": m["id"], "score": m["score"],
                "facts": _compare_facts(m, row["entity_type"], walked["chain"][row["reg_no"]]["company"], row["person"]),
            })
            topic("alert_review")

    for reg in walked["order"]:
        company = walked["chain"][reg]["company"]
        risk = jurisdiction_risk(company["country"])
        if risk:
            level = _raise(level, "high" if risk["risk_level"] == "very_high" else "medium")
            reasons.append(f"{company['name']} is in {company['country']}, a {risk['risk_level'].replace('_', '-')} risk jurisdiction.")
            topic("high_risk_country")
            indicators.append({"kind": "jurisdiction", "company": company["name"], "risk": risk})
        found = shell_indicators(company, today)
        if "untraceable_owner" in found:
            level = _raise(level, "medium")
            reasons.append(f"{company['name']} has a corporate owner with no registration number, so the people behind it cannot be identified.")
            topic("shell")
        suspected = len(found) >= 2
        if suspected:
            high = bool(risk) or "untraceable_owner" in found
            level = _raise(level, "high" if high else "medium")
            reasons.append(f"{company['name']} shows shell company indicators ({', '.join(f.replace('_', ' ') for f in found)}).")
            topic("shell")
        if found:
            indicators.append({"kind": "shell", "company": company["name"], "found": found,
                               "suspected": suspected, "company_data": company})

    for owner in walked["not_in_registry"]:
        alerts.append({"kind": "owner_not_in_registry", "name": owner["name"],
                       "reg_no": owner["reg_no"]})
    for owner in walked["too_deep"]:
        alerts.append({"kind": "chain_too_deep", "name": owner["name"], "reg_no": owner["reg_no"]})
    for owner in walked["missing_lookups"]:
        alerts.append({"kind": "not_looked_up", "name": owner["name"], "reg_no": owner["reg_no"]})
    for item in unscreened:
        alerts.append({"kind": "not_screened", **item})
    for number, alert in enumerate(alerts, 1):
        alert["id"] = f"A{number}"

    status = "pending_analyst_review" if alerts else "ok"
    return {
        "status": status, "root": root, "level": level, "provisional": bool(alerts),
        "reasons": reasons, "hits": hits, "open_alerts": alerts, "indicators": indicators,
        "unscreened": unscreened,
        "missing": {"lookups": [{"name": o["name"], "reg_no": o["reg_no"]}
                                for o in walked["missing_lookups"]],
                    "screenings": [{"name": u["name"], "entity_type": u["entity_type"]}
                                   for u in unscreened]},
        "screened": [{"name": r["name"], "entity_type": r["entity_type"], "role": r["role"],
                      "company": r["company"], "decision": r["summary"]["decision"],
                      "matches": r["summary"]["matches"]} for r in rows],
        "chain": [{"reg_no": r, "name": walked["chain"][r]["company"]["name"],
                   "depth": walked["chain"][r]["depth"]} for r in walked["order"]],
        "policy_queries": [POLICY_QUERIES[t] for t in topics],
        "policy_topics": topics,
    }
