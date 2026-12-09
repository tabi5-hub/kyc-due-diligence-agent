# KYC Due-Diligence Agent

A Google ADK agent that does KYC due diligence on companies for the fictional Northwind Bank.
All data is fictional. Portfolio project 2; project 1 is `../bank-knowledge-agent` (RAG over
Northwind policies).

**Idea: code decides, the LLM narrates, a human approves.** The risk level, open alerts and
policy topics come from fixed, tested rules. The LLM writes the words around them. Nothing is
finalized until a person clicks Approve.

## Flow
1. `company_lookup`: find the company (reg no or name, exact then fuzzy) in the mock registry.
2. Walk the ownership chain: look up every corporate owner (up to 3 levels).
3. `sanctions_check`: screen every name (company, directors, owners) against the sanctions and
   PEP lists with rapidfuzz. `>= 92` match, `80-91.99` possible match (needs review), `< 80` clear.
4. `assess_risk`: fixed rules give the level (low/medium/high), reasons, open alerts and the
   policy topics to search. A possible match is an open alert: the rating is only provisional
   (`pending_analyst_review`) until an analyst resolves it.
5. `bank_policy_search`: retrieval from project 1 (no LLM call), only for the topics the facts
   trigger. A clean company runs no policy search.
6. DRAFT report with fixed sections: Company, Screening, Indicators, Open alerts, Policy,
   Rating, Recommended actions. Actions must cite retrieved policy text, or they are left out.
7. Human approval (two steps, see below), then `finalize_report`.

## Approval step
Turn 1 ends with the DRAFT and asks for a decision. In turn 2 you decide in chat, for example
`approve, note: checked the registry extract` or `approve and clear A1`. The agent then calls
`finalize_report`, which is wrapped in `FunctionTool(..., require_confirmation=True)`, so ADK
pauses and shows an approval card. The card shows the exact note and the exact alerts being
cleared. `finalize_report` checks the cleared alerts against the open alerts that `assess_risk`
stored (never the model's list) and refuses if any open alert is not cleared. Reject, or say
"reject" in chat, and nothing is finalized.

## Setup
```bash
uv sync
cp .env.example .env      # fill in every variable; .env is gitignored
```
Needs Python 3.12 and uv. `BANK_KB_PATH` must point to a checkout of project 1 with its index
built (`uv run python -m northwind_agent.ingest` there).

## Run
```bash
uv run adk web agents     # open the printed URL, pick kyc_agent
uv run pytest             # offline: no model, no network (integration tests use local models)
```
Prompts: `Run due diligence on Harbourlight Logistics Ltd` (clean), `Run due diligence on
Windmere Components Ltd` (sanctioned owner two levels up), `Run due diligence on Orlake Marine
Holdings Ltd` (near-match, open alert). `agents/kyc_agent/data/TRAPS.md` lists all traps.

## Eval
8 cases: two clean companies, traps a to e, one unknown company. Each case is one turn (the
draft). Checks are plain Python, so no LLM judge and no extra model calls:
- ADK `tool_trajectory_avg_score`, `ANY_ORDER` (parallel calls change the order), names only.
- A custom metric (`evals/metrics.py`): required lookups and screened names, the `assess_risk`
  result, exactly the expected policy searches, report sections pasted word for word, no `null`
  or "verified" claims, no action without a retrieved citation, no `finalize_report` in turn 1.

```bash
PYTHONPATH=. KYC_MAX_RPM=12 uv run adk eval agents/kyc_agent evals/kyc.evalset.json \
  --config_file_path evals/test_config.json --parallelism 1 --print_detailed_results
```
`KYC_MAX_RPM=12` makes the agent wait between model calls to stay under 15 requests per minute.
Failure details also go to `evals/results/check_details.jsonl`. After editing
`evals/ground_truth.py`, rebuild the set with `PYTHONPATH=. uv run python evals/build_evalset.py`.
The approval click itself cannot be driven by ADK eval; it is covered by offline tests and by hand.

RESULTS_PLACEHOLDER

## Notes
- Project 1's Qdrant index allows one process at a time. If it is busy, `bank_policy_search`
  returns `unavailable` and the integration tests skip.
- Tracing goes to Langfuse (EU cloud) when the Langfuse keys are set; traces are named
  `kyc-due-diligence`.
- The dev UI has no text box on the approval card, so the approver's note is what you typed in chat.
- Names are screened only against mock lists. Nothing verifies anyone's identity.
