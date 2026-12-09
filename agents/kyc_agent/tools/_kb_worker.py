"""Retrieval-only worker for project 1 (bank-knowledge-agent). NOT imported by the agent.

It is run INSIDE project 1's environment, so the two projects keep separate dependencies:

    uv run --project $BANK_KB_PATH python _kb_worker.py --query "..." --role compliance

It calls project 1's own `retrieve.search_candidates` (role filter and superseded-document
exclusion happen there, inside the Qdrant query) and `retrieve.rerank`. It never calls an LLM
and never re-implements any filter. Prints ONE JSON object on the last stdout line.

Status values: "ok", "unavailable" (index locked by another process, or not built), "error".
"""

import argparse
import contextlib
import dataclasses
import json
import sys


def run(query: str, role: str) -> dict:
    # Imports are inside the function so a missing project 1 install becomes a JSON error.
    from northwind_agent.config import Settings
    from northwind_agent.retrieve import IndexMissingError, rerank, search_candidates
    from northwind_agent.store import open_client

    settings = Settings()
    try:
        client = open_client(settings)
    except RuntimeError as exc:
        # Qdrant local mode: only one process may open the folder.
        if "already accessed" in str(exc):
            return {"status": "unavailable", "reason": f"Qdrant index is locked by another process: {exc}"}
        raise
    try:
        candidates = search_candidates(query, role, client, settings, include_superseded=False)
    except IndexMissingError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    finally:
        client.close()  # release the lock before the slow rerank step
    hits = rerank(query, candidates, settings)
    return {"status": "ok", "query": query, "role": role,
            "hits": [dataclasses.asdict(h) for h in hits]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--role", required=True)
    args = parser.parse_args()
    try:
        # Model loaders may print progress; keep stdout clean for the JSON line.
        with contextlib.redirect_stdout(sys.stderr):
            result = run(args.query, args.role)
    except Exception as exc:  # noqa: BLE001 - the caller needs JSON, never a traceback
        result = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
