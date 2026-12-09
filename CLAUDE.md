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
- `agents/kyc_agent/tools/`: `company_lookup`, `sanctions_check`, `bank_policy_search`;
  `_common.py` (data loading, name normalising); `_kb_worker.py` (runs in project 1's env).
- `agents/kyc_agent/data/`: mock JSON and `TRAPS.md` (ground truth for tests and evals).
- `agents/kyc_agent/tracing.py`: `init_tracing()`, idempotent; off without Langfuse keys.
- `tests/`, `evals/` (empty until the eval session).

## Rules
- Secrets only in `.env` (gitignored; do not read it). Keep `.env.example` names-only and in sync.
  Variables: GOOGLE_GENAI_USE_VERTEXAI, GOOGLE_API_KEY, KYC_MODEL, LANGFUSE_PUBLIC_KEY,
  LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL, BANK_KB_PATH.
- Model name comes from `KYC_MODEL` only. Never hard-code one, never use gemini-3.6-flash.
- Only fictional data. No real people or companies.
- `../bank-knowledge-agent` is read-only. Ask before changing anything there.
- `bank_policy_search` is retrieval only (project 1's `search_candidates` + `rerank`), role
  `compliance`, run via `uv run --project $BANK_KB_PATH`. No LLM call there. Never re-implement
  project 1's role or superseded filters. A locked or missing index returns
  `{"status": "unavailable", ...}`, never a crash.
- Every tool returns a dict with a `status` field. Tools are plain functions with type hints and
  docstrings (ADK builds the model-facing schema from them).
- Screening thresholds (token_sort_ratio on normalised names): >= 92 match, 80-91.99
  possible_match_review, < 80 clear. A near-match must never be reported as a match or as clear.
- Ownership chains: screen owners that are companies by looking them up and walking up (max 3
  levels). Trap e depends on it.
- Tests: no network, no LLM. Only `BANK_KB_PATH` is read from `.env` (tests/conftest.py).
  Integration tests skip while project 1's index is locked.
- `uv run pytest`, then a conventional commit and push after each step. Add dependencies with
  `uv add`. Check ADK docs/source instead of guessing APIs.

## Plan (later sessions)
gather facts -> sanctions/PEP -> policy lookup -> risk report (low/medium/high) with citations
-> STOP for human approval (ADK tool confirmation, `FunctionTool(require_confirmation=True)`)
-> final report. Then an ADK eval set with expected tool calls for 8 cases, built from `TRAPS.md`.
