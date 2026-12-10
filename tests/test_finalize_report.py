"""Human approval: clearance check, citation check, exact approval hint, gate, rejection. Offline."""

import asyncio

import pytest
from google.adk.tools import FunctionTool

from agents.kyc_agent.callbacks import RateLimiter, confirm_with_exact_hint
from agents.kyc_agent.tools import _state
from agents.kyc_agent.tools.finalize_report import (build_hint, check_citations, check_clearance,
                                                    check_reviewers, distinct_reviewers,
                                                    finalize_report)
from tests.helpers import FakeToolContext, full_assessment, simulate_call

TOOL = FunctionTool(finalize_report, require_confirmation=True)
DOC = "policy-sanctions-screening.md"
RETRIEVED = [{"doc_id": DOC, "title": "Sanctions Screening Policy"}]
CITED = f"Sanctions Screening Policy ({DOC})"
ARGS = {"reg_no": "NRL-0100204", "approver_note": "Compared registry extracts.",
        "cleared_alerts": ["A1"], "reviewers": ["Ana", "Marko"], "policy_section": f"- {CITED}: alerts are reviewed.",
        "recommended_actions": f"- Review the alert ({CITED})."}
CLEAN_ARGS = {**ARGS, "reg_no": "NRL-0100101", "cleared_alerts": []}


def with_retrieved(state):
    _state.record_retrieved(state, RETRIEVED)
    return state


@pytest.fixture
def orlake():
    return with_retrieved(full_assessment("NRL-0100204")[1].state)  # one open alert, A1


@pytest.fixture
def clean():
    return with_retrieved(full_assessment("NRL-0100101")[1].state)  # no alerts


@pytest.fixture
def both():
    ctx = full_assessment("NRL-0100204")[1]
    full_assessment("NRL-0100101", ctx)
    return with_retrieved(ctx.state)


def run(args, ctx):
    return asyncio.run(simulate_call(TOOL, args, ctx))


def assessment_of(state, reg="NRL-0100204"):
    return _state.get_assessment(state, reg)


def finalized(state, reg):
    return reg in (state.get(_state.FINALS) or {})


# ---- check_clearance: against the alerts assess_risk stored, never the model's list ----

def test_clearance_ok_when_every_open_alert_is_named(orlake):
    check = check_clearance(assessment_of(orlake), ["A1"])
    assert check["ok"] and [a["id"] for a in check["cleared"]] == ["A1"]


@pytest.mark.parametrize("named", [[], None, [""], ["  "]])
def test_clearance_refuses_when_open_alert_not_named(orlake, named):
    check = check_clearance(assessment_of(orlake), named)
    assert not check["ok"] and check["reason"] == "blocked_open_alerts"
    assert [a["id"] for a in check["uncleared"]] == ["A1"]


def test_clearance_refuses_made_up_ids_even_with_the_real_one(orlake):
    check = check_clearance(assessment_of(orlake), ["A1", "A9"])
    assert not check["ok"] and check["reason"] == "invalid_cleared_alerts"
    assert check["unknown_ids"] == ["A9"]


def test_clearance_made_up_id_alone_clears_nothing(orlake):
    check = check_clearance(assessment_of(orlake), ["A2"])
    assert not check["ok"] and [a["id"] for a in check["uncleared"]] == ["A1"]


def test_clearance_ignores_case_and_duplicates(orlake):
    assert check_clearance(assessment_of(orlake), [" a1 ", "A1"])["ok"]


def test_clearance_with_no_alerts(clean):
    a = assessment_of(clean, "NRL-0100101")
    assert check_clearance(a, [])["ok"]
    assert not check_clearance(a, ["A1"])["ok"]  # nothing to clear


@pytest.mark.parametrize("assessment", [None, {}, {"status": "unknown_company"}])
def test_clearance_never_ok_without_an_assessment(assessment):
    assert check_clearance(assessment, [])["reason"] == "no_assessment"


def test_unscreened_name_alert_must_be_cleared_too():
    ctx = FakeToolContext()
    from agents.kyc_agent.tools.assess_risk import assess_risk
    from agents.kyc_agent.tools.company_lookup import company_lookup

    company_lookup("NRL-0100108", ctx)
    assess_risk("NRL-0100108", ctx)
    alerts = assessment_of(ctx.state, "NRL-0100108")["open_alerts"]
    assert alerts and all(a["kind"] == "not_screened" for a in alerts)
    assert not check_clearance(assessment_of(ctx.state, "NRL-0100108"), [])["ok"]


# ---- check_citations: nothing cited that was not retrieved, every action cited ----

def test_citations_ok_when_retrieved_and_actions_cited():
    result = check_citations(f"- {CITED}: x.", f"- Act ({CITED}).", {DOC: "t"})
    assert result["ok"] and result["cited"] == [DOC]


def test_citation_of_a_document_that_was_not_retrieved_is_refused():
    result = check_citations(f"- {CITED}", "- Act (policy-made-up.md).", {DOC: "t"})
    assert not result["ok"] and result["unknown"] == ["policy-made-up.md"]
    assert not check_citations("see policy-made-up.md", "None: no policy text was retrieved.", {DOC: "t"})["ok"]


def test_action_without_a_citation_is_refused():
    result = check_citations("", "- Escalate immediately.", {DOC: "t"})
    assert not result["ok"] and result["uncited_actions"] == ["- Escalate immediately."]
    assert not check_citations("", "Freeze the assets", {DOC: "t"})["ok"]  # plain line, no bullet


def test_actions_with_nothing_retrieved_are_refused():
    assert not check_citations("", "- Review annually.", {})["ok"]


@pytest.mark.parametrize("actions", ["None: no policy text was retrieved.", "None.", ""])
def test_no_actions_is_fine(actions):
    assert check_citations("No policy search was triggered by the findings.", actions, {})["ok"]


# ---- the hint shows exactly what is passed ----

def test_hint_contains_exact_note_and_exact_alert_list(orlake):
    hint = build_hint(ARGS, orlake)
    assert '"Compared registry extracts."' in hint and "NRL-0100204" in hint
    assert "A1:" in hint and "Orlak Maritime Holdings" in hint and "score 88.9" in hint
    assert "Open alerts NOT cleared:\n  none" in hint
    assert f"Policy documents cited: {DOC}" in hint and "BLOCKED" not in hint


def test_hint_shows_uncleared_alerts_and_blocked_line(orlake):
    hint = build_hint({**ARGS, "cleared_alerts": []}, orlake)
    assert "Alerts you are clearing, exactly:\n  none" in hint
    assert "Open alerts NOT cleared:\n  A1:" in hint and "BLOCKED" in hint


def test_hint_shows_a_note_with_odd_characters_verbatim(orlake):
    note = 'Checked "ID"; ok\nsecond line'
    assert f'"{note}"' in build_hint({**ARGS, "approver_note": note}, orlake)


def test_hint_flags_citations_that_were_never_retrieved(orlake):
    hint = build_hint({**ARGS, "recommended_actions": "- Act (policy-made-up.md)."}, orlake)
    assert "Cited but never retrieved: policy-made-up.md" in hint and "BLOCKED" in hint


# ---- the callback and ADK's real gate, end to end ----

def test_approval_card_is_requested_with_the_exact_hint(orlake):
    ctx = FakeToolContext(orlake)
    response = run(ARGS, ctx)
    assert response["status"] == "awaiting_approval"
    assert len(ctx.requested) == 1
    assert ctx.requested[0]["hint"] == build_hint(ARGS, orlake)
    assert ctx.actions.skip_summarization is True
    assert not finalized(orlake, "NRL-0100204")  # nothing finalized yet


def test_request_that_would_be_refused_shows_no_card(orlake):
    ctx = FakeToolContext(orlake)
    response = run({**ARGS, "cleared_alerts": []}, ctx)
    assert response["status"] == "blocked_open_alerts" and response["open_alerts"] == ["A1"]
    assert ctx.requested == []


def test_unretrieved_citation_shows_no_card_and_finalizes_nothing(orlake):
    ctx = FakeToolContext(orlake)
    bad = {**ARGS, "policy_section": "- Invented Policy (policy-made-up.md): says so."}
    response = run(bad, ctx)
    assert response["status"] == "invalid_citations"
    assert response["unknown_citations"] == ["policy-made-up.md"] and ctx.requested == []
    assert not finalized(orlake, "NRL-0100204")


def test_uncited_action_is_refused(orlake):
    response = run({**ARGS, "recommended_actions": "- Freeze the assets."}, FakeToolContext(orlake))
    assert response["status"] == "invalid_citations" and response["uncited_actions"]


def test_approved_and_clean_finalizes_with_the_note(clean):
    ctx = FakeToolContext(clean)
    run(CLEAN_ARGS, ctx)  # first call: card
    response = run(CLEAN_ARGS, ctx.resumed(True))
    assert response["status"] == "final" and response["finalized"] is True
    assert "Approver note: Compared registry extracts." in response["report"]
    assert "Final rating: LOW" in response["report"] and "rovisional" not in response["report"]
    assert "\nStatus: FINAL\n" in response["report"] and "DRAFT" not in response["report"]
    assert clean[_state.FINALS]["NRL-0100101"]["level"] == "low"


def test_approved_with_cleared_alert_finalizes_and_lists_it(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    response = run(ARGS, ctx.resumed(True))
    assert response["status"] == "final" and response["cleared_alerts"] == ["A1"]
    report = response["report"]
    assert "Final rating: LOW" in report and "rovisional" not in report
    assert "- A1: cleared by Ana and Marko" in report and "[cleared by Ana and Marko]" in report
    assert report.count("Status: FINAL") == 1 and "pending_analyst_review" not in report
    assert "## Open alerts" not in report and "## Alerts" in report
    assert "Reviewers: Ana and Marko." in report


def test_rejected_finalizes_nothing(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    response = run(ARGS, ctx.resumed(False))
    assert response == {"status": "rejected", "finalized": False}
    assert not finalized(orlake, "NRL-0100204")


def test_tool_body_rechecks_even_if_the_callback_is_bypassed(orlake):
    # Direct call, no callback, as if confirmed: the model's empty list must not finalize.
    ctx = FakeToolContext(orlake)
    result = finalize_report("NRL-0100204", "ok", [], ["Ana", "Marko"], ARGS["policy_section"],
                             ARGS["recommended_actions"], ctx)
    assert result["status"] == "blocked_open_alerts" and not finalized(orlake, "NRL-0100204")


def test_tool_body_rechecks_citations_even_if_the_callback_is_bypassed(orlake):
    ctx = FakeToolContext(orlake)
    result = finalize_report("NRL-0100204", "ok", ["A1"], ["Ana", "Marko"], "see policy-made-up.md",
                             "None.", ctx)
    assert result["status"] == "invalid_citations" and not finalized(orlake, "NRL-0100204")


def test_tool_body_trusts_state_not_the_models_list(orlake):
    ctx = FakeToolContext(orlake)
    for named in (["A2", "A3"], ["A1", "A2"]):
        result = finalize_report("NRL-0100204", "ok", named, ["Ana", "Marko"], ARGS["policy_section"],
                                 ARGS["recommended_actions"], ctx)
        assert result["status"] == "invalid_cleared_alerts"
    assert not finalized(orlake, "NRL-0100204")


def test_state_changed_after_the_card_is_still_refused(clean):
    # Card was shown for a clean report; then an open alert appears. Approval must not finalize.
    ctx = FakeToolContext(clean)
    run(CLEAN_ARGS, ctx)
    clean[_state.ASSESSMENTS]["NRL-0100101"] = {
        **assessment_of(clean, "NRL-0100101"), "status": "pending_analyst_review",
        "open_alerts": [{"id": "A1", "kind": "possible_match", "name": "x", "role": "r",
                         "company": "c", "matched_name": "m", "matched_list": "sanctions",
                         "matched_id": "S", "score": 85.0, "facts": []}]}
    response = run(CLEAN_ARGS, ctx.resumed(True))
    assert response["status"] == "blocked_open_alerts" and not finalized(clean, "NRL-0100101")


def test_other_tools_are_untouched_by_the_callback(clean):
    class Other:
        name = "company_lookup"

    assert confirm_with_exact_hint(Other(), {}, FakeToolContext(clean)) is None


def test_finalize_without_assessment_is_refused():
    ctx = FakeToolContext({})
    assert run(ARGS, ctx)["status"] == "no_assessment"
    assert ctx.requested == []


# ---- two companies in one session do not mix ----

def test_clean_company_is_not_blocked_by_another_companys_alert(both):
    ctx = FakeToolContext(both)
    run(CLEAN_ARGS, ctx)
    assert run(CLEAN_ARGS, ctx.resumed(True))["status"] == "final"
    assert finalized(both, "NRL-0100101") and not finalized(both, "NRL-0100204")


def test_alert_of_one_company_cannot_be_cleared_through_the_other(both):
    # A1 exists for Orlake only. Naming it for the clean company is an unknown id.
    result = run({**CLEAN_ARGS, "cleared_alerts": ["A1"]}, FakeToolContext(both))
    assert result["status"] == "invalid_cleared_alerts"


def test_open_alert_still_blocks_after_the_other_company_was_finalized(both):
    ctx = FakeToolContext(both)
    run(CLEAN_ARGS, ctx)
    run(CLEAN_ARGS, ctx.resumed(True))
    result = run({**ARGS, "cleared_alerts": []}, FakeToolContext(both))
    assert result["status"] == "blocked_open_alerts" and not finalized(both, "NRL-0100204")


def test_a_company_never_assessed_cannot_borrow_anothers_assessment(both):
    result = run({**CLEAN_ARGS, "reg_no": "NRL-0100102"}, FakeToolContext(both))
    assert result["status"] == "no_assessment"
    assert run({**CLEAN_ARGS, "reg_no": ""}, FakeToolContext(both))["status"] == "no_assessment"


# ---- model rate limiter ----

def test_rate_limiter_spaces_calls_and_is_off_by_default(monkeypatch):
    now, slept = [0.0], []
    limiter = RateLimiter(clock=lambda: now[0], sleep=slept.append)
    monkeypatch.delenv("KYC_MAX_RPM", raising=False)
    limiter(None, None)
    assert slept == []
    monkeypatch.setenv("KYC_MAX_RPM", "12")  # one call per 5 seconds
    limiter(None, None)
    limiter(None, None)
    limiter(None, None)
    assert slept == [5.0, 10.0]


@pytest.mark.parametrize("decoration", ["***", "---", "___", "* * *"])
def test_markdown_rules_are_not_actions(decoration):
    actions = f"None: no policy text was retrieved.\n{decoration}"
    assert check_citations("", actions, {})["ok"]
    assert not check_citations("", f"- Act\n{decoration}", {})["ok"]  # the real action still needs a citation


# ---- four-eyes rule: a possible-match alert needs two different named reviewers ----

@pytest.mark.parametrize("names", [[], None, ["Ana"], ["Ana", "ana"], ["Ana", " ANA "], ["Ana", ""], ["", " "]])
def test_one_reviewer_cannot_clear_a_possible_match(orlake, names):
    ctx = FakeToolContext(orlake)
    response = run({**ARGS, "reviewers": names}, ctx)
    assert response["status"] == "pending_second_review" and response["finalized"] is False
    assert ctx.requested == []  # no approval card for a doomed request
    assert not finalized(orlake, "NRL-0100204")


def test_one_reviewer_is_refused_in_the_tool_body_too(orlake):
    ctx = FakeToolContext(orlake)
    result = finalize_report("NRL-0100204", "ok", ["A1"], ["Ana"], ARGS["policy_section"],
                             ARGS["recommended_actions"], ctx)
    assert result["status"] == "pending_second_review" and not finalized(orlake, "NRL-0100204")


def test_one_reviewer_stays_refused_even_after_a_click(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    response = run({**ARGS, "reviewers": ["Ana"]}, ctx.resumed(True))
    assert response["status"] != "final" and not finalized(orlake, "NRL-0100204")


def test_two_different_reviewers_clear_it_and_both_names_are_stored(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    response = run(ARGS, ctx.resumed(True))
    assert response["status"] == "final" and response["reviewers"] == ["Ana", "Marko"]
    assert orlake[_state.FINALS]["NRL-0100204"]["reviewers"] == ["Ana", "Marko"]


def test_hint_shows_both_reviewer_names_and_the_login_limit(orlake):
    hint = build_hint(ARGS, orlake)
    assert "Ana, Marko" in hint and "not authenticated" in hint and "BLOCKED" not in hint


def test_hint_blocks_with_one_reviewer(orlake):
    hint = build_hint({**ARGS, "reviewers": ["Ana"]}, orlake)
    assert "BLOCKED" in hint and "Ana" in hint


def test_clearing_a_non_match_alert_needs_no_second_reviewer():
    # not_screened and similar alerts are coverage gaps, not discounted matches.
    alert = {"id": "A1", "kind": "not_screened"}
    assert check_reviewers([alert], [])["ok"] and check_reviewers([alert], ["Ana"])["ok"]
    assert check_reviewers([], [])["ok"]
    assert not check_reviewers([{"id": "A1", "kind": "possible_match"}], ["Ana"])["ok"]
    assert check_reviewers([{"id": "A1", "kind": "possible_match"}], ["Ana", "Marko"])["ok"]


def test_clean_company_needs_no_reviewers(clean):
    ctx = FakeToolContext(clean)
    run({**CLEAN_ARGS, "reviewers": []}, ctx)
    assert run({**CLEAN_ARGS, "reviewers": []}, ctx.resumed(True))["status"] == "final"


def test_distinct_reviewers_keeps_first_spelling_and_order():
    assert distinct_reviewers(["Ana  Kos", "marko", "ANA kos", "Marko"]) == ["Ana Kos", "marko"]


# ---- report layout ----

def test_draft_rating_has_status_on_its_own_line_after_a_blank_line():
    for reg in ("NRL-0100204", "NRL-0100101"):
        rating = full_assessment(reg)[0]["report_sections"]["rating"]
        lines = rating.splitlines()
        assert lines[-2] == "" and lines[-1].startswith("Status: DRAFT")
        assert not any("Status:" in ln for ln in lines[:-1])


def test_draft_orlake_rating_is_provisional_with_status_pending():
    rating = full_assessment("NRL-0100204")[0]["report_sections"]["rating"]
    assert rating.startswith("Provisional rating: LOW.") and "Status: DRAFT (pending_analyst_review)" in rating


def test_alerts_section_shows_each_state():
    from agents.kyc_agent.tools.report import alerts_section

    alerts = assessment_of(full_assessment("NRL-0100204")[1].state)["open_alerts"]
    assert alerts_section(alerts).startswith("- [open] A1:")
    assert alerts_section(alerts, {"A1": ["Ana", "Marko"]}).startswith("- [cleared by Ana and Marko] A1:")
    assert alerts_section([]) == "None."


def test_final_report_layout(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    report = run(ARGS, ctx.resumed(True))["report"]
    assert "Final rating: LOW" in report and "Provisional" not in report and "provisional" not in report
    assert "pending_analyst_review" not in report and "DRAFT" not in report
    assert report.count("Status:") == 1 and "\nStatus: FINAL\n" in report + "\n"
    assert "Approver note: Compared registry extracts." in report
    assert "- A1: cleared by Ana and Marko" in report
    assert "## Alerts" in report and "Open alerts" not in report


def test_decision_prompt_has_no_stray_space_or_angle_brackets():
    from agents.kyc_agent.tools.report import decision_prompt

    for reg in ("NRL-0100204", "NRL-0100101", "NRL-0100205"):
        prompt = full_assessment(reg)[0]["report_sections"]["decision_prompt"]
        assert " ," not in prompt and "<" not in prompt and ">" not in prompt
        assert prompt == decision_prompt(assessment_of(full_assessment(reg)[1].state, reg))
    assert "reviewers: Ana, Marko" in full_assessment("NRL-0100204")[0]["report_sections"]["decision_prompt"]
    assert "reviewers" not in full_assessment("NRL-0100101")[0]["report_sections"]["decision_prompt"]


# ---- final report polish: full stop after the rating, done actions marked done ----

def test_rating_header_has_a_full_stop_and_reasons_on_their_own_line():
    final = full_assessment("NRL-0100101")[0]["report_sections"]["rating"]
    assert final.splitlines()[:3] == ["Rating: LOW.", "", "Reasons:"]
    draft = full_assessment("NRL-0100204")[0]["report_sections"]["rating"]
    assert draft.splitlines()[1:3] == ["", "Reasons:"]


def test_final_rating_has_a_full_stop_and_reasons_on_their_own_line(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    report = run(ARGS, ctx.resumed(True))["report"]
    assert "Final rating: LOW.\n\nReasons:\n" in report and "Final rating: LOW Reasons" not in report


DRAFT_ACTIONS = (f"- Discount the possible match with a second reviewer if the evidence supports it ({CITED}).\n"
                 f"- Keep the decision and rationale on file for 5 years ({CITED}).\n"
                 f"- Do not open the account while the sanctions alert is open ({CITED}).")


def test_second_reviewer_action_is_marked_done_after_two_reviewers_cleared_the_match(orlake):
    ctx = FakeToolContext(orlake)
    args = {**ARGS, "recommended_actions": DRAFT_ACTIONS}
    run(args, ctx)
    actions = run(args, ctx.resumed(True))["report"].split("## Recommended actions\n\n")[1].split("\n\n## ")[0]
    lines = actions.splitlines()
    assert lines[0].startswith("- [done: A1 cleared by Ana and Marko] Discount the possible match")
    assert lines[1].startswith("- Keep the decision")  # record keeping is still to do: unchanged
    assert lines[2].startswith("- [no longer applies: A1 cleared] Do not open the account")


def test_actions_are_left_alone_when_no_possible_match_was_cleared(clean):
    ctx = FakeToolContext(clean)
    args = {**CLEAN_ARGS, "recommended_actions": DRAFT_ACTIONS}
    run(args, ctx)
    report = run(args, ctx.resumed(True))["report"]
    assert "[done" not in report and "[no longer" not in report
    assert DRAFT_ACTIONS in report


def test_wrapped_bullets_are_marked_as_one_item():
    from agents.kyc_agent.tools.report import mark_done_actions

    cleared = [{"id": "A1", "kind": "possible_match"}]
    text = "- Discount the match with a second\n  reviewer (policy.md).\n- Keep records (policy.md)."
    out = mark_done_actions(text, cleared, {"A1": ["Ana", "Marko"]}).splitlines()
    assert out[0] == "- [done: A1 cleared by Ana and Marko] Discount the match with a second reviewer (policy.md)."
    assert out[1] == "- Keep records (policy.md)."


def test_marked_actions_still_pass_the_citation_check():
    # Marking happens after the citation check; the marked text must also stay citation-clean.
    from agents.kyc_agent.tools.report import mark_done_actions

    cleared = [{"id": "A1", "kind": "possible_match"}]
    marked = mark_done_actions(DRAFT_ACTIONS, cleared, {"A1": ["Ana", "Marko"]})
    assert check_citations("", marked, {DOC: "t"})["ok"]
