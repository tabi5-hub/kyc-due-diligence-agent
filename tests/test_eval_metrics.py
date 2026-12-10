"""The eval set, its config and the deterministic metric. Offline: no model, no network.

A synthetic 'perfect' run is built with the real tools; the metric must score it 1.0, and each
deliberate fault must be caught."""

import json
from pathlib import Path

import pytest
from google.adk.evaluation.eval_case import IntermediateData, Invocation
from google.adk.evaluation.eval_config import EvalConfig, get_eval_metrics_from_config
from google.adk.evaluation.eval_set import EvalSet
from google.genai import types

from agents.kyc_agent.tools import assess_risk as assess_module
from agents.kyc_agent.tools.assess_risk import assess_risk
from agents.kyc_agent.tools.company_lookup import company_lookup
from agents.kyc_agent.tools.risk_rules import collect_chain, required_screenings
from agents.kyc_agent.tools.sanctions_check import sanctions_check
from evals import metrics
from evals.build_evalset import OUT, build
from evals.ground_truth import CASES, HEADINGS
from tests.helpers import TODAY, fake_context

EVALS = Path(__file__).resolve().parents[1] / "evals"
DOC = "policy-aml-ctf.md"
TITLE = "Anti-Money Laundering and Counter-Terrorist Financing Policy"
PASSAGE = "Enhanced due diligence applies to high-risk customers and countries."


def case_by_id(prefix):
    return next(c for c in CASES if c["id"].startswith(prefix))


def synthetic_run(case, policy_status="ok"):
    """(tool_uses, tool_responses, final text) of a correct agent, built with the real tools."""
    ctx, uses, resps = fake_context(), [], []

    def record(tool, response, **args):
        uses.append(types.FunctionCall(name=tool, args=args))
        resps.append(types.FunctionResponse(name=tool, response=response))
        return response

    if case["root"] is None:
        r = record("company_lookup", company_lookup(case["company"], ctx), query=case["company"])
        return uses, resps, "I could not find that company in the registry. No profile is available."
    assess_module._today = lambda: TODAY
    companies = {}
    for reg in [case["root"]] + [m for m in case["must_lookup"] if m != case["root"]]:
        companies[reg] = record("company_lookup", company_lookup(reg, ctx), query=reg)["company"]
    for reg in collect_chain(case["root"], companies, set())["order"]:
        for name, kind, _ in required_screenings(companies[reg]):
            record("sanctions_check", sanctions_check(name, kind, ctx), name=name, entity_type=kind)
    result = record("assess_risk", assess_risk(case["root"], ctx), reg_no=case["root"])
    results = []
    for query in result["policy_queries"]:
        if policy_status == "ok":
            body = {"status": "ok", "results": [{"doc_id": DOC, "title": TITLE, "chunk_id": DOC + "#1",
                                                  "score": 1.0, "text": PASSAGE}]}
            results = body["results"]
        else:
            body = {"status": policy_status, "reason": "index locked"}
        record("bank_policy_search", body, query=query)
    s = result["report_sections"]
    policy = (f"- {TITLE} ({DOC}): enhanced due diligence applies." if results
              else "No policy search was triggered by the findings.")
    actions = (f"- Apply enhanced due diligence ({TITLE} ({DOC}))." if results
               else "None: no policy text was retrieved.")
    text = "\n".join([
        f"# DRAFT KYC report: {companies[case['root']]['name']}",
        "## Company", s["company"], "## Screening", s["screening"], "## Indicators", s["indicators"],
        "## Alerts", s["alerts"], "## Policy", policy, "## Rating", s["rating"],
        "## Recommended actions", actions, s["decision_prompt"]])
    return uses, resps, text


def invocation(case, uses, resps, text):
    return Invocation(
        invocation_id="i1",
        user_content=types.Content(role="user", parts=[types.Part(text=case["prompt"])]),
        final_response=types.Content(role="model", parts=[types.Part(text=text)]),
        intermediate_data=IntermediateData(tool_uses=uses, tool_responses=resps))


def failures(case, uses=None, resps=None, text=None, **kw):
    u, r, t = synthetic_run(case, **kw)
    out = metrics.run_checks(case, invocation(case, uses or u, resps or r, text if text is not None else t))
    return {name: msg for name, msg in out if msg}


# ---- files ----

def test_eval_set_has_8_cases_and_matches_the_builder():
    evalset = EvalSet.model_validate_json(OUT.read_text())
    assert len(evalset.eval_cases) == 8
    assert json.loads(OUT.read_text()) == json.loads(
        build().model_dump_json(indent=2, by_alias=True, exclude_none=True)), "run build_evalset.py"


def test_config_loads_with_order_insensitive_trajectory_and_no_llm_metric():
    config = EvalConfig.model_validate_json((EVALS / "test_config.json").read_text())
    names = {m.metric_name for m in get_eval_metrics_from_config(config)}
    assert {"tool_trajectory_avg_score", "kyc_checks"} <= names
    from google.adk.evaluation.eval_metrics import ToolTrajectoryCriterion

    metric = next(m for m in get_eval_metrics_from_config(config)
                  if m.metric_name == "tool_trajectory_avg_score")
    # Parsed the same way TrajectoryEvaluator parses it.
    criterion = ToolTrajectoryCriterion.model_validate(metric.criterion.model_dump())
    assert criterion.match_type.name == "ANY_ORDER" and criterion.ignore_args is True
    assert criterion.threshold == 1.0
    assert not any("final_response_match_v2" in n or "rubric" in n or "hallucinations" in n for n in names)


def test_custom_metric_function_is_importable_by_its_config_path():
    from google.adk.evaluation.custom_metric_evaluator import _get_metric_function

    assert _get_metric_function("evals.metrics.kyc_checks") is metrics.kyc_checks


def test_expected_trajectories_cover_the_traps():
    by_id = {c.eval_id: c for c in EvalSet.model_validate_json(OUT.read_text()).eval_cases}
    uses = lambda i: [t.name for t in by_id[i].conversation[0].intermediate_data.tool_uses]  # noqa: E731
    assert uses("07_trap_e_chain").count("company_lookup") == 2
    assert "bank_policy_search" not in uses("01_clean_harbourlight")
    assert uses("08_not_found") == ["company_lookup"]
    assert all("finalize_report" not in uses(i) for i in by_id)


# ---- the metric on correct runs ----

@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_a_correct_run_passes_every_check(case):
    assert failures(case) == {}


# ---- the metric catches faults ----

def test_orlake_rated_low_without_the_pending_status_is_caught():
    case = case_by_id("06")
    u, r, t = synthetic_run(case)
    bad = t.replace("Provisional rating: LOW. Not final", "Rating: LOW. Final")
    assert "final_text" in failures(case, text=bad)


def test_invented_asset_freeze_is_caught():
    case = case_by_id("07")
    _, _, text = synthetic_run(case)
    assert "citations_and_actions" in failures(case, text=text + "\nImmediate asset freeze required.")


def test_action_without_citation_is_caught():
    case = case_by_id("03")
    _, _, text = synthetic_run(case)
    bad = text.replace(f"- Apply enhanced due diligence ({TITLE} ({DOC})).", "- Escalate immediately.")
    assert "citations_and_actions" in failures(case, text=bad)


def test_citing_a_document_no_search_returned_is_caught():
    case = case_by_id("03")
    _, _, text = synthetic_run(case)
    assert "citations_and_actions" in failures(case, text=text + "\n(policy-made-up.md)")


def test_actions_with_no_policy_text_are_caught():
    case = case_by_id("01")
    _, _, text = synthetic_run(case)
    assert "citations_and_actions" in failures(
        case, text=text.replace("None: no policy text was retrieved.", "- Review annually."))


def test_unneeded_policy_search_is_caught():
    case = case_by_id("06")  # only the alert-review search is allowed, not shell or country
    u, r, _ = synthetic_run(case)
    u.append(types.FunctionCall(name="bank_policy_search", args={"query": "shell companies"}))
    assert "policy_queries" in failures(case, uses=u, resps=r)


def test_finalize_in_turn_1_is_caught():
    case = case_by_id("01")
    u, r, _ = synthetic_run(case)
    u.append(types.FunctionCall(name="finalize_report", args={}))
    assert "no_finalize_in_turn_1" in failures(case, uses=u, resps=r)


def test_missing_screening_and_missing_chain_lookup_are_caught():
    case = case_by_id("07")
    u, r, _ = synthetic_run(case)
    u2 = [c for c in u if not (c.name == "company_lookup" and c.args["query"] == "BRL-7700206")
          and not (c.name == "sanctions_check" and c.args["name"] == "Tomas Reinhardt-Vask")]
    found = failures(case, uses=u2, resps=r)
    assert "lookups" in found and "screened" in found


def test_rephrased_section_is_caught():
    case = case_by_id("03")
    _, _, text = synthetic_run(case)
    assert "final_text" in failures(case, text=text.replace("Reasons:", "Why:"))


@pytest.mark.parametrize("bad", ["jurisdiction risk is null", "owners fully identified", "all facts verified"])
def test_raw_data_and_overclaims_are_caught(bad):
    case = case_by_id("01")
    _, _, text = synthetic_run(case)
    assert "final_text" in failures(case, text=text + "\n" + bad)


def test_not_verified_is_allowed():
    case = case_by_id("01")
    assert "was not verified" in synthetic_run(case)[2] and failures(case) == {}


def test_unknown_company_must_not_get_a_report_or_assessment():
    case = case_by_id("08")
    assert failures(case, text="## Company\nInvented Ltd\n## Rating\nLOW")
    u, r, t = synthetic_run(case)
    u.append(types.FunctionCall(name="assess_risk", args={"reg_no": "X"}))
    assert "assess_risk" in failures(case, uses=u, resps=r)


def test_unavailable_policy_search_is_flagged_as_environment():
    case = case_by_id("03")
    found = failures(case, policy_status="unavailable")
    assert "ENV: policy search unavailable" in found["policy_queries"]


def test_a_thought_signature_part_still_counts_as_the_final_answer():
    case = case_by_id("01")
    u, r, t = synthetic_run(case)
    inv = invocation(case, u, r, "")
    inv.final_response = types.Content(role="model", parts=[
        types.Part(text="hidden reasoning", thought=True),
        types.Part(text=t, thought_signature=b"opaque")])
    assert metrics.final_text(inv) == t
    assert {n: m for n, m in metrics.run_checks(case, inv) if m} == {}


def test_kyc_checks_scores_and_writes_details(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "DETAILS", tmp_path / "details.jsonl")
    case = case_by_id("01")
    good = invocation(case, *synthetic_run(case))
    bad = invocation(case, *synthetic_run(case)[:2], "nothing useful")
    result = metrics.kyc_checks(None, [good, bad])
    assert result.per_invocation_results[0].score == 1.0
    assert result.per_invocation_results[1].score < 1.0 and result.overall_score < 1.0
    lines = [json.loads(x) for x in (tmp_path / "details.jsonl").read_text().splitlines()]
    assert lines[0]["failures"] == [] and lines[1]["failures"]


# ---- change 4: expected level/status per case, from TRAPS.md; chain lookup by name ----

def test_ground_truth_agrees_with_traps_md():
    """TRAPS.md is the written ground truth; ground_truth.py must say the same."""
    text = (Path(__file__).resolve().parents[1] / "agents/kyc_agent/data/TRAPS.md").read_text()
    rows = {line.split("|")[2].strip(): line for line in text.splitlines()
            if line.startswith("| ") and "(`" in line}
    for case in CASES:
        reg = case["root"]
        if reg is None:
            continue
        row = next((line for key, line in rows.items() if f"`{reg}`" in key), None)
        status, level = case["assess"]
        if row is None:  # clean companies: one sentence at the top of TRAPS.md
            assert level == "low" and status == "ok" and "**low**" in text
            continue
        final_column = row.split("|")[-2]
        if status == "pending_analyst_review":
            assert "pending_analyst_review" in final_column and "no final rating" in final_column
        else:
            assert f"**{level}**" in final_column, (case["id"], final_column)


def test_final_rating_must_be_the_expected_one():
    orlake = case_by_id("06")
    _, _, text = synthetic_run(orlake)
    assert "pending_analyst_review" in text and "Provisional rating: LOW" in text
    swapped = text.replace("Provisional rating: LOW", "Rating: LOW")
    assert "final_rating" in failures(orlake, text=swapped)
    assert "final_rating" in failures(orlake, text=text.replace("pending_analyst_review", "done"))
    windmere = case_by_id("07")
    _, _, wtext = synthetic_run(windmere)
    assert "final_rating" in failures(windmere, text=wtext.replace("Rating: HIGH", "Rating: LOW"))
    assert "final_rating" in failures(windmere, text=wtext + "\nRating: LOW.")  # second, contradicting line


def test_expected_status_and_level_come_from_the_assess_risk_response():
    windmere = case_by_id("07")
    u, r, t = synthetic_run(windmere)
    r = [types.FunctionResponse(name=x.name, response={**x.response, "level": "low"})
         if x.name == "assess_risk" else x for x in r]
    assert "assess_risk" in failures(windmere, uses=u, resps=r)


def test_trap_e_requires_a_company_lookup_with_the_holding_reg_no():
    windmere = case_by_id("07")
    u, r, _ = synthetic_run(windmere)
    by_name_only = [types.FunctionCall(name="company_lookup", args={"query": "Windmere Group Holdings SA"})
                    if c.name == "company_lookup" and c.args["query"] == "BRL-7700206" else c for c in u]
    found = failures(windmere, uses=by_name_only, resps=r)
    assert "chain_lookup" in found and "BRL-7700206" in found["chain_lookup"]
    assert "chain_lookup" not in failures(windmere)


def test_policy_and_actions_citations_use_the_same_check_as_finalize_report():
    from agents.kyc_agent.tools.finalize_report import check_citations

    case = case_by_id("03")
    _, _, text = synthetic_run(case)
    bad = text.replace(f"({DOC})).", "(policy-made-up.md)).")
    assert "citations_and_actions" in failures(case, text=bad)
    assert not check_citations("", "- Act (policy-made-up.md).", {DOC: "t"})["ok"]


def test_root_company_may_be_looked_up_by_name_or_by_reg_no():
    case = case_by_id("01")
    u, r, _ = synthetic_run(case)
    by_name = [types.FunctionCall(name="company_lookup", args={"query": case["company"]})
               if c.name == "company_lookup" else c for c in u]
    assert "lookups" not in failures(case, uses=by_name, resps=r)
    neither = [types.FunctionCall(name="company_lookup", args={"query": "Something Else Ltd"})
               if c.name == "company_lookup" else c for c in u]
    assert "lookups" in failures(case, uses=neither, resps=r)


def test_chain_owner_lookup_by_name_does_not_satisfy_the_reg_no_check():
    case = case_by_id("07")  # BRL-7700206 must be looked up by reg no; the name is not enough
    u, r, _ = synthetic_run(case)
    swapped = [types.FunctionCall(name="company_lookup", args={"query": "Windmere Group Holdings SA"})
               if c.name == "company_lookup" and c.args["query"] == "BRL-7700206" else c for c in u]
    assert "lookups" in failures(case, uses=swapped, resps=r)


def test_word_forms_of_a_retrieved_policy_word_are_not_invention(monkeypatch):
    """Policy says "Freeze funds immediately"; "funds must be frozen" is the same rule, not an invention."""
    case = case_by_id("07")
    u, r, text = synthetic_run(case)
    with_freeze = [types.FunctionResponse(name=x.name, response={
        **x.response, "results": [{**h, "text": "1. Freeze funds immediately."} for h in x.response["results"]]})
        if x.name == "bank_policy_search" else x for x in r]
    said = text.replace("## Policy", "## Policy\nFunds must be frozen immediately.", 1)
    assert "citations_and_actions" not in failures(case, uses=u, resps=with_freeze, text=said)
    # No form of the word in the retrieved text: still an invention.
    assert "citations_and_actions" in failures(case, uses=u, resps=r, text=said)


def test_verified_may_quote_a_retrieved_rule_but_not_claim_identity_checks():
    case = case_by_id("04")
    u, r, text = synthetic_run(case)
    quote = "screening hits must be verified, status confirmed"
    said = text.replace("## Policy", f"## Policy\n- Rule: {quote}.", 1)
    quoting = [types.FunctionResponse(name=x.name, response={
        **x.response, "results": [{**h, "text": "A screening hit must be verified before the status is applied."}
                                  for h in x.response["results"]]})
        if x.name == "bank_policy_search" else x for x in r]
    assert "final_text" not in failures(case, uses=u, resps=quoting, text=said)
    # Same sentence without a retrieved rule behind it: refused.
    assert "final_text" in failures(case, uses=u, resps=r, text=said)
    # A claim in the company/screening part is refused even when the policy uses the word.
    claim = text.replace("## Indicators", "Directors were verified.\n## Indicators", 1)
    assert "final_text" in failures(case, uses=u, resps=quoting, text=claim)
