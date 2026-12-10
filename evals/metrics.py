"""Deterministic eval checks for the KYC agent. Plain Python: no LLM judge, no network.

Used as an ADK custom metric (see evals/test_config.json). The score is the share of checks that
passed, so 1.0 means all of them passed. Failure messages go to stdout and to
evals/results/check_details.jsonl, so a failed run says exactly what was wrong.
"""

import json
import re
from pathlib import Path

from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_metrics import EvalMetric, EvalStatus
from google.adk.evaluation.evaluator import EvaluationResult, PerInvocationResult

from agents.kyc_agent.tools._common import normalize_name
from agents.kyc_agent.tools.finalize_report import check_citations
from evals.ground_truth import BY_PROMPT, FORBIDDEN_REGEX, HEADINGS, POLICY_ONLY_WORDS

DETAILS = Path(__file__).with_name("results") / "check_details.jsonl"
SECTIONS = ["company", "screening", "indicators", "alerts", "rating",
            "decision_prompt"]
DOC_ID = re.compile(r"\(([\w\-]+\.md)\)")
RATING_LINE = re.compile(r"(Provisional rating|Rating): (LOW|MEDIUM|HIGH)")


def calls_and_responses(invocation: Invocation) -> tuple[list, list]:
    """Tool calls and responses of one turn, for both shapes ADK may use."""
    data = invocation.intermediate_data
    calls, responses = [], []
    if data is None:
        return calls, responses
    if hasattr(data, "tool_uses"):
        calls, responses = list(data.tool_uses), list(data.tool_responses)
    else:
        for event in data.invocation_events:
            for part in (event.content.parts or []) if event.content else []:
                if part.function_call:
                    calls.append(part.function_call)
                if part.function_response:
                    responses.append(part.function_response)
    return calls, responses


def payload(response) -> dict:
    body = response.response or {}
    if set(body) == {"result"} and isinstance(body["result"], dict):
        body = body["result"]
    return body


def final_text(invocation: Invocation) -> str:
    content = invocation.final_response
    parts = content.parts if content and content.parts else []
    # Skip thought parts only. A part that merely carries a thought_signature is the answer.
    return "".join(p.text or "" for p in parts if not p.thought)


def squash(text: str) -> str:
    return " ".join(text.split())


def section_text(text: str, heading: str) -> str:
    """Text under a '## heading' up to the next '## ' heading."""
    match = re.search(rf"^{re.escape(heading)}\s*$(.*?)(?=^## |\Z)", text, re.S | re.M)
    body = match.group(1) if match else ""
    # The closing question that asks for the decision is not part of any section.
    return "\n".join(ln for ln in body.splitlines() if not ln.startswith("Reply with your decision"))


def run_checks(case: dict, invocation: Invocation) -> list[tuple[str, str | None]]:
    """[(check name, failure message or None)]."""
    calls, responses = calls_and_responses(invocation)
    text = final_text(invocation)
    out: list[tuple[str, str | None]] = []

    def check(name: str, problems: list[str]) -> None:
        out.append((name, "; ".join(problems) or None))

    by_name = lambda n: [c for c in calls if c.name == n]  # noqa: E731
    resp_of = lambda n: [payload(r) for r in responses if r.name == n]  # noqa: E731

    queries = [str((c.args or {}).get("query", "")) for c in by_name("company_lookup")]
    keys = {q.casefold().replace(" ", "") for q in queries} | {normalize_name(q) for q in queries}
    def looked_up(w: str) -> bool:
        if w.casefold().replace(" ", "") in keys or normalize_name(w) in keys:
            return True
        # The prompt names the company, so the agent may rightly look the root up by name.
        return w == case["root"] and normalize_name(case["company"]) in keys

    check("lookups", [f"no company_lookup for {w}" for w in case["must_lookup"] if not looked_up(w)])

    # The trajectory metric ignores args, so the key owner lookups are checked here by name.
    asked = {q.casefold().replace(" ", "") for q in queries}
    check("chain_lookup", [f"company_lookup was never called with {reg} (the owner chain was not "
                           "followed; the trajectory metric ignores args)"
                           for reg in case["chain_lookup"] if reg.casefold() not in asked])

    screened = {normalize_name(str((c.args or {}).get("name", ""))) for c in by_name("sanctions_check")}
    check("screened", [f"{n} was never screened" for n in case["must_screen"]
                       if normalize_name(n) not in screened])

    assess_calls, assess_resp = by_name("assess_risk"), resp_of("assess_risk")
    problems = []
    if case["assess"] is None:
        problems += ["assess_risk was called" for _ in assess_calls]
    elif not assess_resp:
        problems.append("assess_risk never returned")
    else:
        got = (assess_resp[-1].get("status"), assess_resp[-1].get("level"))
        if got != tuple(case["assess"]):
            problems.append(f"assess_risk gave {got}, expected {tuple(case['assess'])}")
    check("assess_risk", problems)

    policy_calls = [str((c.args or {}).get("query", "")) for c in by_name("bank_policy_search")]
    problems = []
    if set(policy_calls) != set(case["policy_queries"]):
        problems.append(f"policy searches {sorted(set(policy_calls))}, expected {case['policy_queries']}")
    unavailable = [r for r in resp_of("bank_policy_search") if r.get("status") != "ok"]
    if unavailable:
        problems.append(f"ENV: policy search {unavailable[0].get('status')}: {unavailable[0].get('reason')}")
    check("policy_queries", problems)

    check("no_finalize_in_turn_1", ["finalize_report was called before the human decided"
                                    for _ in by_name("finalize_report")])

    problems = []
    if not text.strip():
        problems.append("empty final response")
    if case["report"]:
        positions = [text.find(h) for h in HEADINGS]
        if -1 in positions or positions != sorted(positions):
            problems.append("report headings missing or out of order")
        if assess_resp and "report_sections" in assess_resp[-1]:
            sections = assess_resp[-1]["report_sections"]
            problems += [f"section '{k}' was not pasted verbatim" for k in SECTIONS
                         if squash(sections[k]) not in squash(text)]
        problems += [f"missing text: {t}" for t in case["must_text"] if t not in text]
        if "Reply with your decision" not in text:
            problems.append("no decision prompt at the end")
    else:
        problems += [f"unexpected '{h}' section for an unknown company" for h in ("## Company", "## Rating")
                     if h in text]
    # "verified" is forbidden (identities were only screened). One exception: the Policy and
    # actions sections may quote a retrieved rule that uses the word ("a hit must be verified").
    hits_text = " ".join(r["text"] for resp in resp_of("bank_policy_search") if resp.get("status") == "ok"
                         for r in resp.get("results", [])).casefold()
    quoted = re.compile(r"verified", re.I).search(hits_text) is not None
    scan = text
    if quoted:
        for heading in ("## Policy", "## Recommended actions"):
            scan = scan.replace(section_text(text, heading), "")
    problems += [f"forbidden text matched: {p}" for p in case["must_not_regex"] + FORBIDDEN_REGEX
                 if re.search(p, scan if "verified" in p else text, re.I if p in FORBIDDEN_REGEX else 0)]
    check("final_text", problems)

    # The final level and status must be the expected ones (see TRAPS.md), as the user reads them.
    problems = []
    ratings = RATING_LINE.findall(text)
    if case["assess"] is None:
        problems += [f"rating line for an unknown company: {r}" for r in ratings]
    else:
        status, level = case["assess"]
        want = [("Provisional rating" if status == "pending_analyst_review" else "Rating",
                 level.upper())]
        if ratings != want:
            problems.append(f"rating lines {ratings}, expected {want}")
        if (status == "pending_analyst_review") != ("pending_analyst_review" in text):
            problems.append(f"status text wrong: expected status {status}")
    check("final_rating", problems)

    results = [r for resp in resp_of("bank_policy_search") if resp.get("status") == "ok"
               for r in resp.get("results", [])]
    doc_ids = {r["doc_id"] for r in results}
    retrieved = " ".join(r["text"] for r in results).casefold()
    problems = [f"cites {d}, which no search returned" for d in DOC_ID.findall(text) if d not in doc_ids]
    problems += [f"'{family[0]}' (or a form of it) appears but no retrieved policy text says it"
                 for family in POLICY_ONLY_WORDS
                 if any(w in text.casefold() for w in family)
                 and not any(w in retrieved for w in family)]
    if case["report"]:
        # The same function finalize_report uses: nothing cited that was not retrieved, and every
        # action cites a retrieved document (or the section says there is none).
        cites = check_citations(section_text(text, "## Policy"),
                                section_text(text, "## Recommended actions"), doc_ids)
        problems += [f"policy/actions cite {d}, which no search returned" for d in cites["unknown"]]
        problems += [f"action without a retrieved citation: {a[:60]}" for a in cites["uncited_actions"]]
    check("citations_and_actions", problems)
    return out


def kyc_checks(eval_metric: EvalMetric, actual_invocations: list[Invocation],
               expected_invocations: list[Invocation] | None = None,
               conversation_scenario=None) -> EvaluationResult:
    per_invocation, scores = [], []
    for actual, expected in zip(actual_invocations, expected_invocations or actual_invocations):
        prompt = "".join(p.text or "" for p in actual.user_content.parts).strip()
        case = BY_PROMPT[prompt]
        results = run_checks(case, actual)
        failed = [(n, m) for n, m in results if m]
        score = (len(results) - len(failed)) / len(results)
        scores.append(score)
        per_invocation.append(PerInvocationResult(
            actual_invocation=actual, expected_invocation=expected, score=score,
            eval_status=EvalStatus.PASSED if not failed else EvalStatus.FAILED))
        DETAILS.parent.mkdir(exist_ok=True)
        with DETAILS.open("a") as f:
            f.write(json.dumps({"case": case["id"], "score": score,
                                "failures": [{"check": n, "why": m} for n, m in failed]}) + "\n")
        for n, m in failed:
            print(f"KYC_CHECK_FAIL {case['id']} [{n}] {m}")
    overall = sum(scores) / len(scores) if scores else 0.0
    return EvaluationResult(overall_score=overall, per_invocation_results=per_invocation,
                            overall_eval_status=EvalStatus.PASSED if overall == 1.0 else EvalStatus.FAILED)
