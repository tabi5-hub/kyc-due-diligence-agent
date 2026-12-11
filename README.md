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
git config core.hooksPath .githooks   # pre-commit hook: runs uv run pytest -q, blocks on failure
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

Latest: 3 full runs on 2026-12-10, code at commit `58899b9`. Model: the one in `KYC_MODEL`
(gemini-3.5-flash-lite), temperature 0, `KYC_MAX_RPM=12`, `--parallelism 1`. Pass rate is
passed runs out of 3, for each metric.

| Case | Trajectory | Checks | Model calls | Tool calls | Tokens (mean) | Time (mean) |
|---|---|---|---|---|---|---|
| 01 Harbourlight (clean) | 3/3 | 3/3 | 4 | 5 | 14,385 | 20 s |
| 02 Oakheart (clean, holding chain) | 3/3 | 3/3 | 5 | 7 | 19,367 | 37 s |
| 03 Vantor (a, sanctioned owner) | 3/3 | 3/3 | 5 | 6 | 22,550 | 35 s |
| 04 Calloway (b, PEP director) | 3/3 | 3/3 | 7 | 9 | 34,274 | 38 s |
| 05 Blue Heron (c, shell) | 3/3 | 3/3 | 6 | 9 | 27,924 | 36 s |
| 06 Orlake (d, near-match) | 3/3 | 3/3 | 5 | 6 | 22,166 | 35 s |
| 07 Windmere (e, chain) | 3/3 | 3/3 | 6 | 11 | 28,022 | 35 s |
| 08 Unknown company | 3/3 | 3/3 | 2 | 1 | 6,281 | 15 s |

24/24 on both metrics. The call counts were identical in all 3 runs. 120 model calls in total,
never above the 15 requests/min limit; ADK retried a few model "503 high demand" replies
(0 to 2 per run), which are not in the call counts. Durations include the rate limiter's pacing
waits, so they are not a latency benchmark.

**Smoke run on the final code.** One run of all 8 cases on 2026-12-10, commit `edf3c62` (adds
model retry/fallback, the report polish and the Langfuse `eval` environment on top of the
3-run commit): trajectory 8/8, checks 8/8. No call needed the fallback model. The 3-run table
above is from commit `58899b9`.

**Read this number with care.** The checks were tightened and loosened while these runs were
going (see Eval history), so the 3/3 is a pass rate on the final metric, which was adjusted after
earlier failures. The agent code did not change. Three runs per case at temperature 0 show the
agent is stable on these 8 cases, not that it always passes.

## Langfuse trace

![Langfuse trace of one run: Orlake draft](docs/langfuse-trace.png)

One manual `adk web` run, "Run due diligence on Orlake Marine Holdings Ltd" (the draft, turn 1),
2026-12-10, read from the Langfuse trace above:

| | |
|---|---|
| Duration | 25.2 s |
| Tokens | about 22k |
| Cost | $0.007 at paid-tier prices ($0 on the free tier) |
| Model calls | 5 (`call_llm`: 7.0, 6.8, 6.0, 2.6 and 2.9 s) |
| Tool calls | 6: `company_lookup`, 3 x `sanctions_check`, `assess_risk`, `bank_policy_search` |

The tool spans are fast (0.00 s) except `bank_policy_search`, at about 2.0 s. It starts a
separate `uv run` process in project 1. Most of the 25 s is model time: the five `call_llm`
spans add up to 25.2 s. The `(merged tools)` span is ADK's wrapper for the parallel tool batch,
not an extra call. The trace name is `kyc-due-diligence`, set by `tracing.py`.

**Compared with the older design.** A manual run on 2026-12-09, before `assess_risk`, the code-written
report and the approval step, took about 6.4 s, about 10k tokens, 4 model calls and 5 tool calls.
This run is about 4 times slower with about twice the tokens, one more model call and one more
tool call. I have only that run's summary numbers, not its trace, so I cannot say from the data
which part of the new design costs what, and I do not claim a cause. The eval table above is the
more reliable guide to cost: 4 to 7 model calls and 6k to 34k tokens per case.

## Eval history

Every failure below was a bug in the eval metric, not in the agent. The agent's behaviour was
the same throughout; only the checks changed. There were four metric bugs (three were expected,
a fourth showed up in a later batch):

| # | Metric bug | Failures it caused |
|---|---|---|
| 1 | Required the root company to be looked up by registration number. The prompt gives the company name, so the agent rightly looked it up by name. | Check `lookups` failed in 7 of 8 cases in the first complete run (all but the unknown-company case). |
| 2 | A `***` markdown line in Recommended actions counted as an action without a citation. | Check `citations_and_actions` failed in case 05 (Blue Heron) in the first complete run. |
| 3 | Wanted the literal word "frozen". The policy says "Freeze funds immediately", the agent wrote "funds must be frozen". Fixed: any form of a retrieved word is accepted. | Cases 03 and 07 failed in 2 of 3 runs of the next batch (4 failed case runs). |
| 4 | Forbids the word "verified" (we only screen names). The agent paraphrased the PEP procedure ("a screening hit must be verified"). Fixed: the Policy and actions sections may quote a retrieved rule that uses the word; a claim anywhere else is still refused. | Case 04 failed once, in the batch after that. |

| Run | Trajectory | Checks |
|---|---|---|
| First complete run (bugs 1 and 2) | 8/8 | 1/8 |
| After fixing bugs 1 and 2 | 8/8 | 8/8 |
| 3 repeat runs (bug 3) | 24/24 | 22/24 |
| 3 repeat runs (bug 4) | 24/24 | 23/24 |
| 3 repeat runs, final metric (table above) | 24/24 | 24/24 |

Each fix has a test, and each loosened check keeps a test that the unsafe version is still
caught: an uncited "asset freeze" and a claim that directors were verified.

**About the "asset freeze" finding from the first manual test.** In the first Windmere test
(about 15:37 on 2026-12-09) the agent recommended freezing funds, and the line carried no policy
citation. The bank's Sanctions Screening Policy does say "Freeze funds immediately" for a true
match, so the content was not invented: it was uncited. What that run retrieved cannot be checked,
because it was not traced (Langfuse was rejecting every trace at the time because of swapped keys,
HTTP 401), so there is no record of it. The rule since then is that a recommended action must cite
a passage that a policy search actually returned, and the report omits it otherwise.

## Design decisions

- **Code decides, the LLM narrates, a human approves.** The risk level, open alerts and policy
  topics come from `assess_risk` (plain tested Python). The model cannot pass in facts: tools
  record what they see in session state and `assess_risk` reads it. The report sections that
  carry facts are written by code and pasted verbatim. The model writes only the Policy and
  Recommended actions sections, and `finalize_report` waits for a person.
- **A near-match is never a match and never clear.** A possible match becomes an open alert, the
  rating stays provisional, and the agent does not decide whether it is the same party.
- **Names are screened, not verified.** The report says so; the eval fails on "verified" claims.
- **Four-eyes rule from the cited policy.** The Sanctions Screening Policy says "Discounting a
  match needs a second reviewer". So clearing a possible-match alert needs two different named
  reviewers; with one, `finalize_report` returns `pending_second_review`. Limitation: the demo
  has no login, so reviewer names are typed in chat and are not authenticated.
- **Nothing is cited that was not retrieved.** `bank_policy_search` records the documents it
  returns, and `finalize_report` and the eval metric reject any other citation and any
  recommended action without one.
- **Clean reports cite no policy, on purpose.** A clean company runs no policy search. The only
  low-risk review interval in project 1's corpus ("every 5 years") is in the Account Opening
  and KYC Procedure, which covers personal accounts and "does not cover business customers".
  Applying it to a company would misapply a rule, so the report says no policy was triggered.
  Revisit if project 1 gains a business-customer review standard.
- **The eval is deterministic.** No LLM judge: tool trajectory is order-insensitive with
  arguments ignored, plus a custom metric that checks arguments, levels, statuses, pasted
  sections and citations.

**Not covered by eval:** the approval click and turn 2 (ADK eval cannot click Approve). Those are
covered by offline tests of the gate, callbacks and `finalize_report`, and by hand in adk web.

**One manual adk web run for scale** (Langfuse, before the report format was added; numbers as
read from Langfuse by the project owner): about 6.4 s, about 10k tokens, 4 model calls,
5 tool calls. `bank_policy_search` was the slowest step at about 2.2 s (it starts a separate
`uv run` process in project 1 and loads the local embedding and rerank models). The eval cases
above run more model calls because the draft now carries the full report.


## Model resilience

`agents/kyc_agent/resilience.py`. For each model call:

1. `KYC_MODEL` is called with retries and exponential backoff on HTTP 429 and 503: 3 tries in
   total, waits of 1 s then 2 s plus up to 1 s of jitter each, so the fallback starts after at most
   about 5 s of waiting (plus the time of the failed requests).
2. If it still fails with a temporary error (429, 500, 502, 503, 504), `KYC_FALLBACK_MODEL` answers
   (default `gemini-3.1-flash-lite`).
3. If that fails too, the user sees a short message ("The AI model is very busy right now... Nothing
   was changed or finalized. Please try again in a minute."), never the raw error JSON.

Other errors (bad request, bad API key) are not hidden. Which model answered is logged and written
to the call_llm span. Langfuse shows it in that observation's metadata as `answered_by_model` and
`model_fallback_used` (checked in Langfuse for the primary model; the fallback path has not
happened in a real run yet, so it is checked only offline). Offline tests use a fake model that returns 503, including a run through
ADK's real call loop. They do not exercise the retry-with-backoff itself, which is google-genai's
own code configured by `retry_options`; the tests check the configuration only.

**Where the retry settings apply.** They sit on every model request (the agent's `generate_content_config.http_options`), not only on the client. This matters under `adk eval`: ADK's eval runner adds its own retry settings (7 tries, 5 s first wait, 120 s max) to any request that has none, and request settings win over client settings. The smoke run on `edf3c62` used those eval defaults, because ours were then only on the client. ADK fills only an empty slot, so with ours on the request both `adk web` and `adk eval` now use the 3 tries. This is checked offline (a test runs ADK's own eval helper on our request) and confirmed in a real run on 11 Dec 2026: the smoke eval (8/8) shows `retry_options` with `attempts=3`, `initial_delay=1`, `max_delay=8` and codes 429/503 on the `call_llm` span in Langfuse.

Under `adk eval`, traces go to the Langfuse environment `eval`, so they do not mix with manual
`adk web` runs (set `LANGFUSE_TRACING_ENVIRONMENT` yourself to override).

## Notes
- Project 1's Qdrant index allows one process at a time. If it is busy, `bank_policy_search`
  returns `unavailable` and the integration tests skip.
- Tracing goes to Langfuse (EU cloud) when the Langfuse keys are set; traces are named
  `kyc-due-diligence`.
- The dev UI has no text box on the approval card, so the approver's note is what you typed in chat.
- Four-eyes rule: clearing a possible-match alert needs two different named reviewers, otherwise `finalize_report` returns `pending_second_review` and nothing is finalized. The demo has no login, so reviewer names are typed in chat and are NOT authenticated. A real system would take them from the signed-in user.
- Names are screened only against mock lists. Nothing verifies anyone's identity.
