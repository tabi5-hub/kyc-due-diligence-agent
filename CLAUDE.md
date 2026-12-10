# KYC Due-Diligence Agent

Portfolio project 2 for an "AI Engineer (LLMs & Agents)" role (banking clients). Google ADK 2.x
agent doing KYC due diligence on companies for the fictional Northwind Bank. The owner is
learning: explain plans in plain words (what, which library, why). Small steps.

## Stack
Python 3.12, uv, google-adk 2.x, rapidfuzz, pytest, Langfuse EU cloud tracing via
`openinference-instrumentation-google-adk`. Model: Gemini through `GOOGLE_API_KEY`.

## Run
```bash
uv run pytest             # no LLM, no network
uv run adk web agents     # shows only kyc_agent
```

## Layout
- `agents/kyc_agent/agent.py`: `root_agent`. Use relative imports (ADK imports the package as
  `kyc_agent`, tests as `agents.kyc_agent`). No `agents/__init__.py`.
- `agents/kyc_agent/tools/`: `company_lookup`, `sanctions_check`, `assess_risk`,
  `bank_policy_search`, `finalize_report`. Helpers: `_common.py` (data, name normalising),
  `_state.py` (what tools record in session state), `risk_rules.py` (the fixed rules),
  `report.py` (plain-words report sections), `_kb_worker.py` (runs in project 1's env).
- `agents/kyc_agent/callbacks.py`: approval hint, rejection mapping, model rate limiter.
- `agents/kyc_agent/resilience.py`: retry options on every request via
  `generate_content_config` (so `adk eval`'s 7-try default does not apply), 429/503 with backoff, then
  `KYC_FALLBACK_MODEL`, then a friendly message (never raw error JSON). The answering model is
  tagged on the call_llm span (`kyc.answered_by_model`, `kyc.model_fallback_used`).
- `agents/kyc_agent/data/`: mock JSON and `TRAPS.md` (ground truth for tests and evals).
- `agents/kyc_agent/tracing.py`: `init_tracing()`, idempotent; trace name `kyc-due-diligence`;
  off without Langfuse keys.
- `evals/`: `ground_truth.py` (8 cases), `build_evalset.py` (writes `kyc.evalset.json`),
  `metrics.py` (deterministic custom metric), `test_config.json`. `evals/results/` is gitignored.
- `tests/`: offline pytest.

## Design rule: code decides, LLM narrates, human approves
- The risk level, open alerts and policy topics come from `assess_risk` (`risk_rules.py`). The
  LLM never picks or changes them. `company_lookup` and `sanctions_check` record into session
  state via `tool_context`; `assess_risk` reads that state, so the model cannot pass in facts.
- Any `possible_match_review` is an open alert: status `pending_analyst_review`, level only
  provisional, no final rating. So is every name the code expects to be screened but was not
  ("not screened: X"), and every corporate owner not looked up. The code derives the expected
  names (company, directors, owners, and the same up the chain to depth 3).
- State is keyed by `reg_no` (lookups, assessments, finals), so two companies in one session
  never mix; `finalize_report` takes `reg_no`. Two things are shared on purpose: screenings
  (keyed by name: same name, same result) and `kyc_retrieved` (policy doc ids a search returned).
- Report sections (Company, Screening, Indicators, Open alerts, Rating) are written by code and
  pasted verbatim by the LLM. The LLM writes only Policy and Recommended actions. A recommended
  action needs a retrieved policy passage and its citation, otherwise it is left out.
- Policy searches run only for `assess_risk`'s `policy_queries` (empty for clean companies).
- Never claim identities were "verified"; names were only screened against the mock lists.
- `finalize_report` is `FunctionTool(..., require_confirmation=True)`. Two-step flow: turn 1 ends
  with the DRAFT and asks for a decision; turn 2 the human decides in chat, the agent calls
  `finalize_report`, ADK shows the approval card. `callbacks.confirm_with_exact_hint` puts the
  exact note and cleared alerts on the card. `finalize_report.check_clearance` compares the
  model's `cleared_alerts` with the open alerts stored by `assess_risk` and refuses unless every
  open alert is cleared and every id is real. `check_citations` refuses any document cited in
  `policy_section` or `recommended_actions` that `bank_policy_search` did not return, and any
  action without a citation. A possible-match alert also needs two different named `reviewers`
  (else `pending_second_review`; names are typed in chat, not authenticated: no login in the demo).
  The checks run in the callback (no card for a doomed request) and again
  in the tool body. The eval metric uses the same `check_citations`.
  The dev UI has no note box: the note is what the human typed in chat.

## Rules
- Secrets only in `.env` (gitignored; do not read it). Keep `.env.example` names-only and in sync.
  Variables: GOOGLE_GENAI_USE_VERTEXAI, GOOGLE_API_KEY, KYC_MODEL, LANGFUSE_PUBLIC_KEY,
  LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL, BANK_KB_PATH, KYC_FALLBACK_MODEL (optional).
- Model names come from `KYC_MODEL` and `KYC_FALLBACK_MODEL`. Never hard-code one; the only default
  is the owner's `gemini-3.1-flash-lite` for the fallback, in `resilience.py`. Never use gemini-3.6-flash.
- Free model quota: 15 requests/min, 500/day. `KYC_MAX_RPM` turns on a rate limiter in the agent.
  Use it for eval runs (`KYC_MAX_RPM=12`, `--parallelism 1`). The model is used only in the eval
  run and in adk web, never in pytest.
- Only fictional data. No real people or companies.
- `../bank-knowledge-agent` is read-only. Ask before changing anything there.
- `bank_policy_search` is retrieval only (project 1's `search_candidates` + `rerank`), role
  `compliance`, run via `uv run --project $BANK_KB_PATH`. No LLM call there. Never re-implement
  project 1's role or superseded filters. A locked or missing index returns
  `{"status": "unavailable", ...}`, never a crash.
- Every tool returns a dict with a `status` field. Tools are plain functions with type hints and
  docstrings (ADK builds the model-facing schema from them).
- Screening thresholds (token_sort_ratio on normalised names): >= 92 match, 80-91.99
  possible_match_review, < 80 clear. A near-match is never a match and never clear.
- Ownership chains: look up corporate owners and screen their people, up to 3 levels (trap e).
- Tests: no network, no LLM. Only `BANK_KB_PATH` is read from `.env` (tests/conftest.py).
  Integration tests skip while project 1's index is locked.
- Evals: deterministic checks only (no LLM judge). Trajectory match is `ANY_ORDER`, `ignore_args`.
  After changing `ground_truth.py` run `PYTHONPATH=. uv run python evals/build_evalset.py`.
  A test fails if `kyc.evalset.json` is stale.
- Pre-commit hook `.githooks/pre-commit` runs `uv run pytest -q` and blocks the commit on failure.
  Activate once per clone: `git config core.hooksPath .githooks`. Never bypass it (`--no-verify`).
- `uv run pytest`, then a conventional commit and push after each step. Add dependencies with
  `uv add`. Check ADK docs/source instead of guessing APIs.

## Langfuse notes
- Under `adk eval` `tracing.set_environment()` sets the Langfuse environment to `eval`, so eval traces
  do not mix with `adk web` runs (a `LANGFUSE_TRACING_ENVIRONMENT` you set yourself wins).
- Under `adk web` the `invocation [kyc_agent]` span points to a parent span that never reaches
  Langfuse, so the trace showed as "Unknown". `tracing.TraceNamer` sets `langfuse.trace.name`.
- The final answer shows as "Thinking" in Langfuse because Gemini 3 adds an opaque
  `thought_signature` to the text part. The part is not flagged `thought`, so ADK, the report and
  eval treat it as the final response. `evals/metrics.final_text` skips only `thought=True` parts.

## Status
Session 1: tools, mock data, basic agent. Session 2: `assess_risk`, report format, human
approval, 8-case eval set. Ideas for later: approval turn in the eval (needs a multi-turn
scenario), more cases, LLM-judged narrative quality (mind the quota).
