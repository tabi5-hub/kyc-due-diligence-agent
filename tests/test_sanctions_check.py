"""sanctions_check and every trap, end to end over the mock data. No network, no LLM."""

import pytest

from agents.kyc_agent.tools.company_lookup import company_lookup
from agents.kyc_agent.tools.sanctions_check import sanctions_check

TRAP_COMPANIES = {"NRL-0100201", "EST-5520202", "ICA-0044871", "NRL-0100204", "NRL-0100205",
                  "BRL-7700206"}  # BRL-7700206 is trap e's holding company


def screen_company(reg_no, max_depth=3):
    """What the agent is told to do, as plain code: screen the company, its directors and
    owners, and walk company owners upward. Returns [(name, type, result, depth)]."""
    found, seen = [], set()

    def walk(reg, depth):
        if reg in seen or depth > max_depth:
            return
        seen.add(reg)
        company = company_lookup(reg)["company"]
        found.append((company["name"], "entity", sanctions_check(company["name"], "entity"), depth))
        for director in company["directors"]:
            found.append((director["name"], "person",
                          sanctions_check(director["name"], "person"), depth))
        for owner in company["beneficial_owners"]:
            kind = "person" if owner["type"] == "person" else "entity"
            found.append((owner["name"], kind, sanctions_check(owner["name"], kind), depth))
            if owner["type"] == "company" and owner["reg_no"]:
                walk(owner["reg_no"], depth + 1)

    walk(reg_no, 1)
    return found


def decisions(reg_no):
    return {(n, r["decision"]) for n, _, r, _ in screen_company(reg_no)}


def all_companies():
    from agents.kyc_agent.tools._common import load_json

    return [c["reg_no"] for c in load_json("companies.json")["companies"]]


def test_trap_a_sanctioned_beneficial_owner():
    result = sanctions_check("Anselm Korvath", "person")
    assert result["decision"] == "match"
    assert result["matches"][0]["id"] == "SP-001" and result["matches"][0]["list"] == "sanctions"
    assert ("Anselm Korvath", "match") in decisions("NRL-0100201")


def test_trap_b_pep_director_is_a_pep_match_not_a_sanctions_match():
    result = sanctions_check("Helena Brandt-Ouwerkerk", "person")
    assert result["decision"] == "match"
    assert [(m["list"], m["id"]) for m in result["matches"] if m["decision"] == "match"] == [
        ("pep", "PEP-001")
    ]
    assert ("Helena Brandt-Ouwerkerk", "match") in decisions("EST-5520202")


def test_trap_c_shell_names_are_clear_risk_comes_from_company_facts():
    assert {d for _, d in decisions("ICA-0044871")} == {"clear"}
    shell = company_lookup("ICA-0044871")
    assert shell["jurisdiction_risk"] is not None
    assert shell["company"]["employees"] == 0
    assert all(d["nominee"] for d in shell["company"]["directors"])


def test_trap_d_near_match_needs_review_and_is_not_a_match():
    result = sanctions_check("Orlake Marine Holdings Ltd", "entity")
    assert result["decision"] == "possible_match_review"
    top = result["matches"][0]
    assert top["id"] == "SE-001" and 80 <= top["score"] < 92
    # The reviewer can see why it is a different company.
    assert top["details"]["country"] == "Zandoria"
    assert top["details"]["reg_no"] == "ZAN-8800113"
    assert company_lookup("Orlake Marine Holdings Ltd")["company"]["country"] == "Norland"


def test_trap_e_sanctioned_person_two_levels_up():
    chain = screen_company("NRL-0100205")
    direct = [r["decision"] for n, _, r, d in chain if n == "Windmere Group Holdings SA"]
    assert direct and set(direct) == {"clear"}  # the direct owner alone looks clean
    hit = [(n, d) for n, _, r, d in chain if r["decision"] == "match"]
    assert hit == [("Tomas Reinhardt-Vask", 2)]  # found only by walking the chain


def test_clean_companies_are_all_clear():
    for reg in set(all_companies()) - TRAP_COMPANIES:
        assert {d for _, d in decisions(reg)} == {"clear"}, reg


def test_aliases_are_screened():
    result = sanctions_check("Thomas Reinhardt Vask", "person")
    assert result["decision"] == "match" and result["matches"][0]["id"] == "SP-002"


def test_legal_suffix_and_case_do_not_change_the_result():
    assert sanctions_check("ORLAK MARITIME HOLDINGS LTD", "entity")["decision"] == "match"


def test_one_word_of_a_name_is_not_enough():
    assert sanctions_check("Reinhardt", "person")["decision"] == "clear"


def test_pep_list_not_used_for_entities():
    result = sanctions_check("Helena Brandt-Ouwerkerk", "entity")
    assert result["decision"] == "clear"


@pytest.mark.parametrize("name,kind", [("", "person"), ("Someone", "robot")])
def test_invalid_input(name, kind):
    assert sanctions_check(name, kind)["status"] == "invalid_input"
