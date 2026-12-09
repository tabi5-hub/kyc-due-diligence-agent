"""assess_risk over the mock data: one test per trap, plus every rule. No LLM, no network."""

import pytest

from agents.kyc_agent.tools import _state
from agents.kyc_agent.tools.assess_risk import assess_risk
from agents.kyc_agent.tools.company_lookup import company_lookup
from agents.kyc_agent.tools.risk_rules import assess, is_company_name, shell_indicators
from agents.kyc_agent.tools.sanctions_check import sanctions_check
from tests.helpers import TODAY, fake_context, full_assessment

CLEAN = ["NRL-0100101", "NRL-0100102", "NRL-0100103", "NRL-0100104", "NRL-0100105", "EST-5520011",
         "NRL-0100107", "NRL-0100108", "BRL-7700304", "NRL-0100110", "NRL-0100111", "NRL-0100112",
         "PEL-3300217", "MER-9100420"]


@pytest.mark.parametrize("reg", CLEAN)
def test_clean_companies_are_low_with_no_alerts_and_no_policy_search(reg):
    result, _ = full_assessment(reg)
    assert (result["status"], result["level"]) == ("ok", "low")
    assert result["open_alerts"] == [] and result["policy_queries"] == []


def test_holding_with_no_staff_is_not_a_shell():
    result, _ = full_assessment("NRL-0100112")  # Oakheart Holdings: 0 employees, nothing else
    assert result["level"] == "low" and result["indicators"][0]["suspected"] is False


def test_trap_a_sanctioned_owner_is_high():
    result, _ = full_assessment("NRL-0100201")
    assert result["level"] == "high" and result["policy_topics"] == ["sanctions"]
    assert any(h["id"] == "SP-001" for h in result["hits"])


def test_trap_b_pep_director_is_high():
    result, _ = full_assessment("EST-5520202")
    assert result["level"] == "high" and result["policy_topics"] == ["pep"]


def test_trap_c_shell_in_high_risk_country_is_high():
    result, _ = full_assessment("ICA-0044871")
    assert result["level"] == "high"
    assert set(result["policy_topics"]) == {"high_risk_country", "shell"}
    assert result["indicators"][-1]["suspected"] is True


def test_trap_d_near_match_is_an_open_alert_and_blocks_a_final_rating():
    result, ctx = full_assessment("NRL-0100204")
    assert result["status"] == "pending_analyst_review"
    assert result["provisional"] is True
    assert [a["id"] for a in result["open_alerts"]] == ["A1"]
    assert result["open_alerts"][0]["matched_id"] == "SE-001"
    # Policy: only the alert-review topic. No unneeded shell or country search.
    assert result["policy_topics"] == ["alert_review"]
    assert "Provisional rating" in result["report_sections"]["rating"]
    assert "not final" in result["report_sections"]["rating"].lower()
    assert _state.get_assessment(ctx.state, "NRL-0100204")["open_alerts"] == result["open_alerts"]


def test_trap_e_sanctioned_person_two_levels_up_is_high():
    result, _ = full_assessment("NRL-0100205")
    assert result["level"] == "high" and result["policy_topics"] == ["sanctions"]
    assert [c["name"] for c in result["chain"]] == ["Windmere Components Ltd",
                                                   "Windmere Group Holdings SA"]


def test_unscreened_names_and_unlooked_up_owners_become_open_alerts():
    ctx = fake_context()
    company_lookup("NRL-0100205", ctx)  # nothing screened, holding company not looked up
    result = assess_risk("NRL-0100205", ctx)
    assert result["status"] == "pending_analyst_review" and result["provisional"] is True
    kinds = [(a["kind"], a["name"]) for a in result["open_alerts"]]
    assert ("not_looked_up", "Windmere Group Holdings SA") in kinds
    for name in ["Windmere Components Ltd", "Caspian Holloway", "Dorothea Ainsley",
                 "Windmere Group Holdings SA"]:
        assert ("not_screened", name) in kinds
    text = result["report_sections"]["open_alerts"]
    assert "not screened: Caspian Holloway" in text and "not looked up: Windmere Group Holdings SA" in text
    assert "NOT SCREENED" in result["report_sections"]["screening"]
    assert result["missing"]["lookups"] == [{"name": "Windmere Group Holdings SA", "reg_no": "BRL-7700206"}]
    assert {"name": "Caspian Holloway", "entity_type": "person"} in result["missing"]["screenings"]
    assert [a["id"] for a in result["open_alerts"]] == ["A1", "A2", "A3", "A4", "A5"]


def test_expected_names_cover_the_chain_up_to_depth_3():
    ctx = fake_context()
    company_lookup("NRL-0100205", ctx)
    company_lookup("BRL-7700206", ctx)  # looked up, but nobody screened
    result = assess_risk("NRL-0100205", ctx)
    names = {a["name"] for a in result["open_alerts"] if a["kind"] == "not_screened"}
    # the holding's own people are expected too, not just the direct owner
    assert {"Tomas Reinhardt-Vask", "Lucien Barbaroux", "Odette Ferrand"} <= names
    assert all(a["kind"] != "not_looked_up" for a in result["open_alerts"])


def test_alerts_disappear_once_everything_is_screened_and_looked_up():
    ctx = fake_context()
    company_lookup("NRL-0100205", ctx)
    assert assess_risk("NRL-0100205", ctx)["open_alerts"]
    result, _ = full_assessment("NRL-0100205", ctx)
    assert result["status"] == "ok" and result["open_alerts"] == []
    assert _state.get_assessment(ctx.state, "NRL-0100205")["open_alerts"] == []


def test_person_screened_as_entity_does_not_count():
    # A person run through the entity list skips the PEP list and the persons list.
    ctx = fake_context()
    company_lookup("NRL-0100108", ctx)
    sanctions_check("Tern Valley Farms Ltd", "entity", ctx)
    sanctions_check("Fenwick Aldous", "entity", ctx)
    result = assess_risk("NRL-0100108", ctx)
    assert result["status"] == "pending_analyst_review"
    assert [(a["kind"], a["name"], a["entity_type"]) for a in result["open_alerts"]] == [
        ("not_screened", "Fenwick Aldous", "person")]


def test_two_companies_in_one_session_do_not_mix():
    ctx = fake_context()
    orlake, _ = full_assessment("NRL-0100204", ctx)
    clean, _ = full_assessment("NRL-0100101", ctx)
    assert [a["id"] for a in orlake["open_alerts"]] == ["A1"] and clean["open_alerts"] == []
    stored = ctx.state[_state.ASSESSMENTS]
    assert set(stored) == {"NRL-0100204", "NRL-0100101"}
    assert stored["NRL-0100204"]["status"] == "pending_analyst_review"
    assert stored["NRL-0100101"]["status"] == "ok" and stored["NRL-0100101"]["open_alerts"] == []
    assert _state.get_assessment(ctx.state, "NRL-0100101")["level"] == "low"
    assert _state.get_assessment(ctx.state, "NOPE") is None


def test_unknown_company():
    assert assess_risk("NOPE-1", fake_context())["status"] == "unknown_company"


def test_nothing_is_recorded_without_a_context():
    assert company_lookup("NRL-0100101")["status"] == "found"  # no tool_context: no error


def test_report_text_has_no_raw_data_and_no_overclaims():
    for reg in ["NRL-0100101", "ICA-0044871", "NRL-0100204", "NRL-0100205"]:
        result, _ = full_assessment(reg)
        text = "\n".join(result["report_sections"].values())
        assert "null" not in text.lower() and "none)" not in text.lower() and "{" not in text
        assert "was not verified" in text
        assert "fully identified" not in text and "verified and" not in text


def test_screening_section_lists_every_name_checked():
    result, _ = full_assessment("NRL-0100205")
    section = result["report_sections"]["screening"]
    for name in ["Windmere Components Ltd", "Windmere Group Holdings SA", "Tomas Reinhardt-Vask",
                 "Lucien Barbaroux", "Caspian Holloway"]:
        assert name in section


# ---- rule-level tests on synthetic data (each row of the rule table) ----

def company(reg="X-1", country="Norland", employees=10, inc="2010-01-01", directors=None, owners=None):
    return {"reg_no": reg, "name": f"Test {reg} Ltd", "country": country, "employees": employees,
            "incorporation_date": inc, "activity": "testing",
            "directors": directors or [{"name": "Dir One", "nominee": False}],
            "beneficial_owners": owners or [{"name": "Own One", "type": "person", "pct": 100,
                                             "reg_no": None}]}


def clear_screenings(c):
    from agents.kyc_agent.tools.risk_rules import required_screenings
    return {_state.screening_key(n, k): {"name": n, "entity_type": k, "decision": "clear", "matches": []}
            for n, k, _ in required_screenings(c)}


def run_rules(c, extra=None):
    screenings = clear_screenings(c)
    screenings.update(extra or {})
    return assess(c["reg_no"], {c["reg_no"]: c}, screenings, set(), TODAY)


def hit(name, kind, lst, decision, score):
    match = {"list": lst, "id": "L-1", "matched_name": "Listed Name", "matched_on": "name",
             "score": score, "decision": decision, "details": {"country": "Zandoria"}}
    return {_state.screening_key(name, kind): {"name": name, "entity_type": kind,
                                               "decision": decision, "matches": [match]}}


def test_rule_sanctions_match_is_high():
    assert run_rules(company(), hit("Own One", "person", "sanctions", "match", 100))["level"] == "high"


def test_rule_pep_match_is_high():
    assert run_rules(company(), hit("Dir One", "person", "pep", "match", 100))["level"] == "high"


def test_rule_very_high_jurisdiction_is_high_and_high_is_medium():
    assert run_rules(company(country="Zandoria"))["level"] == "high"
    assert run_rules(company(country="Tarsonia"))["level"] == "medium"


def test_rule_review_is_alert_not_level():
    result = run_rules(company(), hit("Own One", "person", "pep", "possible_match_review", 85))
    assert result["status"] == "pending_analyst_review" and result["level"] == "low"


def test_rule_review_never_hides_a_real_match():
    both = hit("Own One", "person", "sanctions", "match", 100)
    result = run_rules(company(), both)
    assert result["open_alerts"] == [] and result["level"] == "high"


def test_rule_two_shell_indicators_is_medium_and_with_high_risk_country_is_high():
    shell = company(employees=0, directors=[{"name": "Nom Services Ltd", "nominee": True}])
    assert run_rules(shell)["level"] == "medium"
    assert run_rules(company(employees=0, country="Tarsonia",
                             directors=[{"name": "Nom Services Ltd", "nominee": True}]))["level"] == "high"


def test_rule_one_shell_indicator_is_not_a_shell():
    assert run_rules(company(employees=0))["level"] == "low"


def test_rule_recent_incorporation_alone_changes_nothing():
    assert run_rules(company(inc="2026-10-01"))["level"] == "low"


def test_rule_untraceable_owner_is_at_least_medium():
    owner = [{"name": "Hidden Co Ltd", "type": "company", "pct": 100, "reg_no": None}]
    assert run_rules(company(owners=owner))["level"] == "medium"


def test_rule_owner_not_in_registry_is_an_alert():
    owner = [{"name": "Ghost Ltd", "type": "company", "pct": 100, "reg_no": "GH-1"}]
    c = company(owners=owner)
    result = assess(c["reg_no"], {c["reg_no"]: c}, clear_screenings(c), {"gh-1"}, TODAY)
    assert result["status"] == "pending_analyst_review"
    assert result["open_alerts"][0]["kind"] == "owner_not_in_registry"


def test_rule_chain_deeper_than_three_levels_is_an_alert():
    def level(i, owner_reg):
        return company(reg=f"L{i}", owners=[{"name": f"Holder {i} Ltd", "type": "company",
                                              "pct": 100, "reg_no": owner_reg}])
    companies = {f"L{i}": level(i, f"L{i + 1}") for i in range(1, 5)}
    companies["L4"]["beneficial_owners"] = [{"name": "Holder 5 Ltd", "type": "company", "pct": 100,
                                             "reg_no": "L5"}]
    companies["L5"] = company(reg="L5")
    screenings = {}
    for c in companies.values():
        screenings.update(clear_screenings(c))
    result = assess("L1", companies, screenings, set(), TODAY)
    assert [c["reg_no"] for c in result["chain"]] == ["L1", "L2", "L3"]
    assert result["open_alerts"][0]["kind"] == "chain_too_deep"


def test_nothing_triggered_is_low_and_no_policy():
    result = run_rules(company())
    assert (result["level"], result["policy_queries"]) == ("low", [])


def test_helpers():
    assert is_company_name("Nominee Director One Ltd") and not is_company_name("Ingrid Salomonsen")
    assert shell_indicators(company(inc="2026-12-01"), TODAY) == ["recent_incorporation"]
