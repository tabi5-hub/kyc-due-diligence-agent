"""company_lookup. No network, no LLM."""

import pytest

from agents.kyc_agent.tools.company_lookup import company_lookup


def test_exact_reg_no_ignores_case_and_spaces():
    result = company_lookup(" nrl-0100201 ")
    assert result["status"] == "found" and result["match_type"] == "reg_no"
    assert result["company"]["name"] == "Vantor Energy Services Ltd"


def test_exact_name_ignores_legal_suffix_and_case():
    result = company_lookup("harbourlight logistics")
    assert result["status"] == "found" and result["match_type"] == "name_exact"
    assert result["company"]["reg_no"] == "NRL-0100101"


def test_fuzzy_name_with_typo():
    result = company_lookup("Harbourlite Logistics Ltd")
    assert result["status"] == "found" and result["match_type"] == "fuzzy"
    assert result["company"]["reg_no"] == "NRL-0100101"


def test_ambiguous_name_returns_suggestions_not_a_guess():
    result = company_lookup("Windmere")
    assert result["status"] == "not_found"
    regs = {s["reg_no"] for s in result["suggestions"]}
    assert {"NRL-0100205", "BRL-7700206"} <= regs


def test_not_found_has_no_profile():
    result = company_lookup("Zxqv Nonexistent Corp")
    assert result["status"] == "not_found" and "company" not in result
    assert result["suggestions"] == []


def test_empty_query():
    assert company_lookup("  ")["status"] == "invalid_input"


def test_profile_flags_high_risk_jurisdiction_and_corporate_owners():
    shell = company_lookup("ICA-0044871")
    assert shell["jurisdiction_risk"]["risk_level"] == "high"
    assert shell["company"]["employees"] == 0
    chain = company_lookup("NRL-0100205")
    assert chain["jurisdiction_risk"] is None
    assert chain["corporate_owners_to_look_up"] == [
        {"name": "Windmere Group Holdings SA", "reg_no": "BRL-7700206", "pct": 100}
    ]


@pytest.mark.parametrize("reg", ["NRL-0100112", "BRL-7700206"])
def test_owner_chain_can_be_walked_by_reg_no(reg):
    assert company_lookup(reg)["status"] == "found"
