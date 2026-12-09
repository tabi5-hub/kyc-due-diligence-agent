"""Human approval: clearance check, exact approval hint, gate, rejection. Offline."""

import asyncio

import pytest
from google.adk.tools import FunctionTool

from agents.kyc_agent.callbacks import RateLimiter, confirm_with_exact_hint
from agents.kyc_agent.tools import _state
from agents.kyc_agent.tools.finalize_report import (build_hint, check_clearance,
                                                    finalize_report)
from tests.helpers import FakeToolContext, full_assessment, simulate_call

TOOL = FunctionTool(finalize_report, require_confirmation=True)
ARGS = {"approver_note": "Compared registry extracts.", "cleared_alerts": ["A1"],
        "policy_section": "Sanctions Screening Policy (policy-sanctions-screening.md)",
        "recommended_actions": "None."}


@pytest.fixture
def orlake():
    return full_assessment("NRL-0100204")[1].state  # one open alert, A1


@pytest.fixture
def clean():
    return full_assessment("NRL-0100101")[1].state  # no alerts


def run(args, ctx):
    return asyncio.run(simulate_call(TOOL, args, ctx))


def assessment_of(state):
    return state[_state.ASSESSMENT]


# ---- check_clearance: the single source of truth ----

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
    assert check_clearance(assessment_of(clean), [])["ok"]
    assert not check_clearance(assessment_of(clean), ["A1"])["ok"]  # nothing to clear


@pytest.mark.parametrize("assessment", [None, {}, {"status": "incomplete", "open_alerts": []}])
def test_clearance_never_ok_without_a_complete_assessment(assessment):
    assert check_clearance(assessment, [])["reason"] == "no_assessment"


# ---- the hint shows exactly what is passed ----

def test_hint_contains_exact_note_and_exact_alert_list(orlake):
    hint = build_hint(ARGS, assessment_of(orlake))
    assert '"Compared registry extracts."' in hint
    assert "A1:" in hint and "Orlak Maritime Holdings" in hint and "score 88.9" in hint
    assert "Open alerts NOT cleared:\n  none" in hint
    assert "BLOCKED" not in hint


def test_hint_shows_uncleared_alerts_and_blocked_line(orlake):
    hint = build_hint({**ARGS, "cleared_alerts": []}, assessment_of(orlake))
    assert "Alerts you are clearing, exactly:\n  none" in hint
    assert "Open alerts NOT cleared:\n  A1:" in hint and "BLOCKED" in hint


def test_hint_shows_a_note_with_odd_characters_verbatim(orlake):
    note = 'Checked "ID"; ok\nsecond line'
    assert f'"{note}"' in build_hint({**ARGS, "approver_note": note}, assessment_of(orlake))


# ---- the callback and ADK's real gate, end to end ----

def test_approval_card_is_requested_with_the_exact_hint(orlake):
    ctx = FakeToolContext(orlake)
    response = run(ARGS, ctx)
    assert response["status"] == "awaiting_approval"
    assert len(ctx.requested) == 1
    assert ctx.requested[0]["hint"] == build_hint(ARGS, assessment_of(orlake))
    assert ctx.actions.skip_summarization is True
    assert _state.FINAL not in orlake  # nothing finalized yet


def test_request_that_would_be_refused_shows_no_card(orlake):
    ctx = FakeToolContext(orlake)
    response = run({**ARGS, "cleared_alerts": []}, ctx)
    assert response["status"] == "blocked_open_alerts" and response["open_alerts"] == ["A1"]
    assert ctx.requested == []


def test_approved_and_clean_finalizes_with_the_note(clean):
    ctx = FakeToolContext(clean)
    run({**ARGS, "cleared_alerts": []}, ctx)  # first call: card
    response = run({**ARGS, "cleared_alerts": []}, ctx.resumed(True))
    assert response["status"] == "final" and response["finalized"] is True
    assert "Approver note: Compared registry extracts." in response["report"]
    assert "Status: FINAL" in response["report"] and "DRAFT" not in response["report"]
    assert clean[_state.FINAL]["level"] == "low"


def test_approved_with_cleared_alert_finalizes_and_lists_it(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    response = run(ARGS, ctx.resumed(True))
    assert response["status"] == "final" and response["cleared_alerts"] == ["A1"]
    assert "Cleared by the approver: A1." in response["report"]


def test_rejected_finalizes_nothing(orlake):
    ctx = FakeToolContext(orlake)
    run(ARGS, ctx)
    response = run(ARGS, ctx.resumed(False))
    assert response == {"status": "rejected", "finalized": False}
    assert _state.FINAL not in orlake


def test_tool_body_rechecks_even_if_the_callback_is_bypassed(orlake):
    # Direct call, no callback, as if confirmed: the model's empty list must not finalize.
    ctx = FakeToolContext(orlake)
    result = finalize_report("ok", [], "p", "a", ctx)
    assert result["status"] == "blocked_open_alerts" and _state.FINAL not in orlake


def test_tool_body_trusts_state_not_the_models_list(orlake):
    ctx = FakeToolContext(orlake)
    assert finalize_report("ok", ["A2", "A3"], "p", "a", ctx)["status"] == "invalid_cleared_alerts"
    assert finalize_report("ok", ["A1", "A2"], "p", "a", ctx)["status"] == "invalid_cleared_alerts"
    assert _state.FINAL not in orlake


def test_state_changed_after_the_card_is_still_refused(clean):
    # Card was shown for a clean report; then an open alert appears. Approval must not finalize.
    ctx = FakeToolContext(clean)
    run({**ARGS, "cleared_alerts": []}, ctx)
    clean[_state.ASSESSMENT] = {**clean[_state.ASSESSMENT], "status": "pending_analyst_review",
                                "open_alerts": [{"id": "A1", "kind": "possible_match", "name": "x",
                                                 "role": "r", "company": "c", "matched_name": "m",
                                                 "matched_list": "sanctions", "matched_id": "S",
                                                 "score": 85.0, "facts": []}]}
    response = run({**ARGS, "cleared_alerts": []}, ctx.resumed(True))
    assert response["status"] == "blocked_open_alerts" and _state.FINAL not in clean


def test_other_tools_are_untouched_by_the_callback(clean):
    class Other:
        name = "company_lookup"

    assert confirm_with_exact_hint(Other(), {}, FakeToolContext(clean)) is None


def test_finalize_without_assessment_is_refused():
    ctx = FakeToolContext({})
    assert run(ARGS, ctx)["status"] == "no_assessment"
    assert ctx.requested == []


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
