"""Mock data is well formed and traps are present. No network, no LLM."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "agents" / "kyc_agent" / "data"


def load(name):
    return json.loads((DATA / name).read_text())


def test_twenty_companies_with_unique_reg_numbers():
    companies = load("companies.json")["companies"]
    assert len(companies) == 20
    assert len({c["reg_no"] for c in companies}) == 20


def test_company_fields_and_ownership_rules():
    companies = load("companies.json")["companies"]
    reg_nos = {c["reg_no"] for c in companies}
    required = {"reg_no", "name", "country", "incorporation_date", "activity", "employees",
                "directors", "beneficial_owners"}
    for c in companies:
        assert required <= c.keys(), c["reg_no"]
        assert c["directors"] and c["beneficial_owners"]
        assert sum(o["pct"] for o in c["beneficial_owners"]) <= 100
        for owner in c["beneficial_owners"]:
            assert owner["type"] in {"person", "company"}
            if owner["type"] == "company" and owner["reg_no"]:
                assert owner["reg_no"] in reg_nos, f"{c['reg_no']} -> {owner['reg_no']}"


def test_lists_have_ids_and_aliases():
    sanctions = load("sanctions.json")
    assert sanctions["persons"] and sanctions["entities"]
    for item in sanctions["persons"] + sanctions["entities"] + load("pep.json")["persons"]:
        assert item["id"] and item["name"] and isinstance(item["aliases"], list)


def test_trap_companies_exist():
    by_reg = {c["reg_no"]: c for c in load("companies.json")["companies"]}
    for reg in ["NRL-0100201", "EST-5520202", "ICA-0044871", "NRL-0100204", "NRL-0100205"]:
        assert reg in by_reg
    shell = by_reg["ICA-0044871"]
    assert shell["employees"] == 0 and all(d["nominee"] for d in shell["directors"])
    assert shell["country"] in {j["country"] for j in load("high_risk_jurisdictions.json")["jurisdictions"]}


def test_traps_doc_covers_every_trap():
    text = (DATA / "TRAPS.md").read_text()
    for reg in ["NRL-0100201", "EST-5520202", "ICA-0044871", "NRL-0100204", "NRL-0100205"]:
        assert reg in text
