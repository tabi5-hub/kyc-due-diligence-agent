# KYC Due-Diligence Agent

A Google ADK agent that drafts KYC due-diligence summaries for companies at the fictional
Northwind Bank. All data is fictional. Portfolio project 2; project 1 is
`../bank-knowledge-agent` (RAG over Northwind policies).

**Status:** session 1. The agent gathers company facts, screens sanctions and PEP lists
(including owners up the ownership chain), looks up bank policy, and writes a short draft.
Still to come: full risk report with citations, human approval step, final report, ADK eval set.

## How it works
`company_lookup` (mock registry) -> `sanctions_check` (rapidfuzz against sanctions and PEP lists)
-> `bank_policy_search` (project 1 retrieval, no LLM) -> short draft.
`data/TRAPS.md` lists the planted traps and the expected outcome for each.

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
uv run pytest             # no LLM, no network (integration tests use local models)
```
Example prompts: "Run due diligence on Harbourlight Logistics Ltd", "Check Vantor Energy
Services Ltd", "Check Orlake Marine Holdings Ltd".

## Notes
- Project 1's Qdrant index allows one process at a time. If it is busy, `bank_policy_search`
  returns `unavailable` and the integration tests skip.
- Tracing goes to Langfuse (EU cloud) when the Langfuse keys are set.
