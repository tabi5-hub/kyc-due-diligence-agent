"""Tool: search Northwind Bank policies (project 1) with retrieval only, no LLM call."""

import json
import os
import subprocess
from pathlib import Path

from google.adk.tools import ToolContext

from ._state import record_retrieved

WORKER = Path(__file__).resolve().parent / "_kb_worker.py"
# The KYC agent is a compliance function, so it reads compliance-level documents.
ROLE = "compliance"
TIMEOUT_SECONDS = 180  # first run may load local models


def run_worker(query: str, role: str) -> dict:
    """Run the worker in project 1's own environment and return its JSON, or a failure dict.

    Never raises: a locked index, a missing project, a timeout or a crash all come back as
    {"status": "unavailable" | "error", "reason": ...}.
    """
    kb_path = os.environ.get("BANK_KB_PATH", "").strip()
    if not kb_path or not Path(kb_path).is_dir():
        return {"status": "unavailable", "reason": "BANK_KB_PATH is not set or not a folder"}
    # An active venv of THIS project must not leak into project 1's `uv run`.
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    command = ["uv", "run", "--frozen", "--project", kb_path, "python", str(WORKER),
               "--query", query, "--role", role]
    try:
        done = subprocess.run(command, capture_output=True, text=True,
                              timeout=TIMEOUT_SECONDS, env=env)
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "reason": f"policy search timed out after {TIMEOUT_SECONDS}s"}
    except OSError as exc:
        return {"status": "unavailable", "reason": f"could not start uv: {exc}"}
    lines = [ln for ln in done.stdout.splitlines() if ln.strip()]
    try:
        return json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        tail = (done.stderr or "").strip().splitlines()[-1:] or ["no output"]
        return {"status": "error", "reason": f"worker exit {done.returncode}: {tail[0]}"}


def bank_policy_search(query: str, tool_context: ToolContext | None = None) -> dict:
    """Search Northwind Bank's internal policies, procedures and standards.

    Use it to find the rule that applies, for example PEP due diligence, high-risk
    countries, sanctions screening, shell companies or beneficial owners. It runs a
    retrieval-only search (no language model), with compliance-level access, and never
    returns superseded documents.

    Args:
        query: What to look up, in plain words (e.g. "enhanced due diligence for a former minister").

    Returns:
        A dict with a "status" field.
        - "ok": "results" lists the best passages, best first. Each has "doc_id" (file name),
          "title", "chunk_id", "score" and "text". Cite doc_id and title in the report.
        - "unavailable": the policy index cannot be used right now (for example it is locked
          by another process). "reason" says why. Tell the user the policy lookup could not be
          done; do not invent policy text.
        - "error": something else failed. "reason" says what.
    """
    query = (query or "").strip()
    if not query:
        return {"status": "error", "reason": "query is empty"}
    result = run_worker(query, ROLE)
    if result.get("status") != "ok":
        return {"status": result.get("status", "error"), "reason": result.get("reason", "unknown")}
    results = [
        {"doc_id": h["source"], "title": h["title"], "chunk_id": h["chunk_id"],
         "score": round(h["score"], 3), "text": h["text"]}
        for h in result["hits"]
    ]
    if tool_context is not None:
        # Remember what was really returned, so a citation can be checked against it later.
        record_retrieved(tool_context.state, results)
    return {"status": "ok", "query": query, "results": results}
