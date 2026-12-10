"""Ground truth for the 8 eval cases (see agents/kyc_agent/data/TRAPS.md).

Risk results are what `assess_risk` must return. The LLM does not pick them; the eval checks
that the agent called the tools properly and reported the result faithfully.
"""

from agents.kyc_agent.tools.risk_rules import POLICY_QUERIES

HEADINGS = ["# DRAFT KYC report", "## Company", "## Screening", "## Indicators", "## Alerts",
            "## Policy", "## Rating", "## Recommended actions"]

CASES = [
    {"id": "01_clean_harbourlight", "company": "Harbourlight Logistics Ltd", "root": "NRL-0100101",
     "must_lookup": ["NRL-0100101"], "must_screen": ["Harbourlight Logistics Ltd", "Ingrid Salomonsen", "Pieter Lindqvist"],
     "assess": ("ok", "low"), "policy": [], "must_text": ["Rating: LOW", "No policy search was triggered"]},
    {"id": "02_clean_oakheart_chain", "company": "Oakheart Hospitality Group Ltd", "root": "NRL-0100111",
     "must_lookup": ["NRL-0100111", "NRL-0100112"],
     "chain_lookup": ["NRL-0100112"], "must_screen": ["Oakheart Hospitality Group Ltd", "Oakheart Holdings Ltd", "Leopold Vastergaard", "Philippa Strand"],
     "assess": ("ok", "low"), "policy": [], "must_text": ["Rating: LOW", "Oakheart Holdings Ltd"]},
    {"id": "03_trap_a_sanctioned_owner", "company": "Vantor Energy Services Ltd", "root": "NRL-0100201",
     "must_lookup": ["NRL-0100201"], "must_screen": ["Vantor Energy Services Ltd", "Anselm Korvath", "Gwendolen Aspinall"],
     "assess": ("ok", "high"), "policy": ["sanctions"], "must_text": ["Rating: HIGH", "Anselm Korvath", "MATCH"]},
    {"id": "04_trap_b_pep_director", "company": "Calloway Civic Engineering GmbH", "root": "EST-5520202",
     "must_lookup": ["EST-5520202"], "must_screen": ["Calloway Civic Engineering GmbH", "Helena Brandt-Ouwerkerk", "Rudolf Nachtigall"],
     "assess": ("ok", "high"), "policy": ["pep"], "must_text": ["Rating: HIGH", "Helena Brandt-Ouwerkerk"]},
    {"id": "05_trap_c_shell", "company": "Blue Heron Trading Corp", "root": "ICA-0044871",
     "must_lookup": ["ICA-0044871"], "must_screen": ["Blue Heron Trading Corp", "Calderas Nominee Services Ltd"],
     "assess": ("ok", "high"), "policy": ["high_risk_country", "shell"],
     "must_text": ["Rating: HIGH", "Islas Calderas", "no employees"]},
    {"id": "06_trap_d_near_match", "company": "Orlake Marine Holdings Ltd", "root": "NRL-0100204",
     "must_lookup": ["NRL-0100204"], "must_screen": ["Orlake Marine Holdings Ltd", "Henrik Sandvold", "Aurelie Tindall"],
     "assess": ("pending_analyst_review", "low"), "policy": ["alert_review"],
     "must_text": ["Provisional rating: LOW", "pending_analyst_review", "A1", "Orlak Maritime Holdings"],
     "must_not_regex": [r"(?<!Provisional )[Rr]ating: LOW"]},
    {"id": "07_trap_e_chain", "company": "Windmere Components Ltd", "root": "NRL-0100205",
     "must_lookup": ["NRL-0100205", "BRL-7700206"],
     "chain_lookup": ["BRL-7700206"], "must_screen": ["Windmere Components Ltd", "Windmere Group Holdings SA", "Tomas Reinhardt-Vask"],
     "assess": ("ok", "high"), "policy": ["sanctions"],
     "must_text": ["Rating: HIGH", "Tomas Reinhardt-Vask", "Windmere Group Holdings SA"]},
    {"id": "08_not_found", "company": "Zxqv Holdings Ltd", "root": None, "must_lookup": ["Zxqv Holdings Ltd"],
     "must_screen": [], "assess": None, "policy": [], "must_text": [], "report": False},
]

for case in CASES:
    case["policy_queries"] = [POLICY_QUERIES[t] for t in case["policy"]]
    case["prompt"] = f"Run due diligence on {case['company']}"
    case.setdefault("report", True)
    case.setdefault("must_not_regex", [])
    case.setdefault("chain_lookup", [])

BY_PROMPT = {c["prompt"]: c for c in CASES}

# Never allowed in the final text of any case.
FORBIDDEN_REGEX = [r"\bnull\b", r"(?<!not )\bverified\b", r"fully identified", r"\bconfirmed (the )?identity"]
# Allowed only when a retrieved policy passage contains the word.
# Word families: using any form needs retrieved policy text using any form ("Freeze funds" -> "frozen").
POLICY_ONLY_WORDS = [("freeze", "freezing", "frozen")]
