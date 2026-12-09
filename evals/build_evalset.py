"""Writes evals/kyc.evalset.json from ground_truth.py. Run: uv run python evals/build_evalset.py

Each case is one turn: the draft. The agent must NOT call finalize_report in this turn; the
human decision (turn 2) and the approval click are covered by offline tests and by hand.
Expected tool calls list names (and sample args); the config compares names, in any order
(parallel calls change the order), allowing extra calls.
"""

import json
from pathlib import Path

from google.adk.evaluation.eval_case import EvalCase, IntermediateData, Invocation
from google.adk.evaluation.eval_set import EvalSet
from google.genai import types

from agents.kyc_agent.tools._common import load_json
from agents.kyc_agent.tools.risk_rules import collect_chain, required_screenings
from evals.ground_truth import CASES

OUT = Path(__file__).with_name("kyc.evalset.json")


def call(tool: str, **args) -> types.FunctionCall:
    return types.FunctionCall(name=tool, args=args)


def every_name(root: str | None) -> list[tuple[str, str]]:
    """Each unique (name, entity_type) the code requires for the root company and its chain."""
    if root is None:
        return []
    companies = {c["reg_no"]: c for c in load_json("companies.json")["companies"]}
    names: dict[str, tuple[str, str]] = {}
    for reg in collect_chain(root, companies, set())["order"]:
        for name, kind, _ in required_screenings(companies[reg]):
            names.setdefault(f"{kind}|{name.casefold()}", (name, kind))
    return list(names.values())


def expected_calls(case: dict) -> list[types.FunctionCall]:
    calls = [call("company_lookup", query=q) for q in case["must_lookup"]]
    calls += [call("sanctions_check", name=n, entity_type=k) for n, k in every_name(case["root"])]
    if case["assess"]:
        calls.append(call("assess_risk", reg_no=case["root"]))
    calls += [call("bank_policy_search", query=q) for q in case["policy_queries"]]
    return calls


def build() -> EvalSet:
    cases = []
    for case in CASES:
        invocation = Invocation(
            invocation_id=f"{case['id']}-turn1",
            user_content=types.Content(role="user", parts=[types.Part(text=case["prompt"])]),
            intermediate_data=IntermediateData(tool_uses=expected_calls(case)),
        )
        cases.append(EvalCase(eval_id=case["id"], conversation=[invocation]))
    return EvalSet(eval_set_id="kyc_due_diligence", name="KYC due diligence, 8 cases",
                   description="Clean x2, traps a-e, unknown company. Turn 1 (draft) only.",
                   eval_cases=cases)


if __name__ == "__main__":
    OUT.write_text(build().model_dump_json(indent=2, by_alias=True, exclude_none=True) + "\n")
    print(f"wrote {OUT}")
