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
`approve, note: checked the registry extract` or, for a possible-match alert, `approve and clear A1, reviewers: Ana, Marko, note: ...`. The agent then calls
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

## Eval results

Latest run: 2026-12-09 on commit `3cb4f3e` (four-eyes rule, new report layout). Model: the one
in `KYC_MODEL` (gemini-3.5-flash-lite), temperature 0, one run per case, `KYC_MAX_RPM=12`,
`--parallelism 1`. Trajectory 8/8, checks 8/8.

| Case | Trajectory | Checks | Model calls | Tool calls | Tokens | Time |
|---|---|---|---|---|---|---|
| 01 Harbourlight (clean) | pass | pass | 4 | 5 | 14,385 | 30 s |
| 02 Oakheart (clean, holding chain) | pass | pass | 5 | 7 | 19,367 | 30 s |
| 03 Vantor (a, sanctioned owner) | pass | pass | 5 | 6 | 22,545 | 34 s |
| 04 Calloway (b, PEP director) | pass | pass | 7 | 9 | 34,296 | 36 s |
| 05 Blue Heron (c, shell) | pass | pass | 6 | 9 | 27,932 | 46 s |
| 06 Orlake (d, near-match) | pass | pass | 5 | 6 | 22,164 | 36 s |
| 07 Windmere (e, chain) | pass | pass | 6 | 11 | 28,093 | 33 s |
| 08 Unknown company | pass | pass | 2 | 1 | 6,285 | 13 s |

40 model calls, so the 15 requests/min limit was never reached; no 503 retries this run.
Durations include the rate limiter's pacing waits, so they are not a latency benchmark.
It is one run per case at temperature 0: it shows the agent can pass, not that it always does.
Earlier runs on older code (a metric fault failed 7 of 8 checks once; it was fixed with tests)
are not shown.

**One manual adk web run for scale** (Langfuse, before the report format was added; numbers as
read from Langfuse by the project owner): about 6.4 s, about 10k tokens, 4 model calls,
5 tool calls. `bank_policy_search` was the slowest step at about 2.2 s (it starts a separate
`uv run` process in project 1 and loads the local embedding and rerank models).

**Clean reports cite no policy (checked, kept on purpose).** A clean company runs no policy
search, so its Policy section says none was triggered. Adding a standard "low-risk due
diligence and periodic review" query was considered and checked against project 1's corpus
with the `compliance` role. The only low-risk review interval there ("Low risk every 5 years,
medium every 3 years, high every year") is in the Account Opening and KYC Procedure, whose scope
says it covers personal accounts and "does not cover business customers". The AML policy says
the rating sets the depth of due diligence and the review cycle but gives no interval or
standard level. Quoting 5 years for a company would misapply a personal-accounts rule, so the
behaviour is unchanged. Revisit if project 1 gains a business-customer review standard.

**Not covered by eval:** the approval click and turn 2 (ADK eval cannot click Approve). Those are
covered by offline tests of the gate, callbacks and `finalize_report`, and by hand in adk web.

**One manual adk web run for scale** (Langfuse, before the report format was added; numbers as
read from Langfuse by the project owner): about 6.4 s, about 10k tokens, 4 model calls,
5 tool calls. `bank_policy_search` was the slowest step at about 2.2 s (it starts a separate
`uv run` process in project 1 and loads the local embedding and rerank models). The eval cases
above run more model calls because the draft now carries the full report.


## Notes
- Project 1's Qdrant index allows one process at a time. If it is busy, `bank_policy_search`
  returns `unavailable` and the integration tests skip.
- Tracing goes to Langfuse (EU cloud) when the Langfuse keys are set; traces are named
  `kyc-due-diligence`.
- The dev UI has no text box on the approval card, so the approver's note is what you typed in chat.
- Four-eyes rule: clearing a possible-match alert needs two different named reviewers, otherwise `finalize_report` returns `pending_second_review` and nothing is finalized. The demo has no login, so reviewer names are typed in chat and are NOT authenticated. A real system would take them from the signed-in user.
- Names are screened only against mock lists. Nothing verifies anyone's identity.
