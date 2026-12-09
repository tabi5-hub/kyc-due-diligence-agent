"""Real worker, run in project 1's own environment. Local models only: no LLM, no network.

Skipped when BANK_KB_PATH is unset, or when project 1's real index is locked or missing
(for example while its eval run holds it). The lock-handling tests use a throwaway index
folder, so they never touch or lock project 1's data/qdrant.
"""

import os
import subprocess
from pathlib import Path

import pytest

from agents.kyc_agent.tools.bank_policy_search import WORKER, run_worker

KB = os.environ.get("BANK_KB_PATH", "")
pytestmark = pytest.mark.skipif(not (KB and Path(KB).is_dir()), reason="BANK_KB_PATH not set")

SUPERSEDED = {"policy-sanctions-screening-2023.md", "policy-lending-credit-2024.md"}
LEVELS = ["public", "staff", "compliance"]


def hits_for(query, role):
    result = run_worker(query, role)
    if result["status"] == "unavailable":
        pytest.skip(f"project 1 index unavailable: {result['reason'][:100]}")
    assert result["status"] == "ok", result
    return result["hits"]


def test_role_filter_is_respected():
    query = "enhanced due diligence for a politically exposed person"
    compliance = hits_for(query, "compliance")
    public = hits_for(query, "public")
    assert compliance and public
    assert "procedure-pep-due-diligence.md" in {h["source"] for h in compliance}
    assert {h["access_level"] for h in public} == {"public"}
    assert "procedure-pep-due-diligence.md" not in {h["source"] for h in public}
    assert all(h["access_level"] in LEVELS for h in compliance)


def test_superseded_documents_are_excluded():
    for query in ["sanctions screening policy", "lending credit policy"]:
        hits = hits_for(query, "compliance")
        assert hits
        assert not SUPERSEDED & {h["source"] for h in hits}
        assert all(h["superseded_by"] is None for h in hits)


def test_unknown_role_is_an_error_not_a_guess():
    result = run_worker("anything", "root")
    if result["status"] == "unavailable":
        pytest.skip("project 1 index unavailable")
    assert result["status"] == "error" and "Unknown role" in result["reason"]


def _with_index_path(path, monkeypatch):
    monkeypatch.setenv("QDRANT_PATH", str(path))


def test_missing_index_is_unavailable(tmp_path, monkeypatch):
    _with_index_path(tmp_path / "empty", monkeypatch)
    assert run_worker("x", "compliance")["status"] == "unavailable"


def test_locked_index_is_unavailable(tmp_path, monkeypatch):
    holder = subprocess.Popen(
        ["uv", "run", "--frozen", "--project", KB, "python", "-c",
         "import sys,time;from qdrant_client import QdrantClient;"
         "c=QdrantClient(path=sys.argv[1]);print('held',flush=True);time.sleep(60)",
         str(tmp_path / "locked")],
        stdout=subprocess.PIPE, text=True,
        env={k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"},
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        _with_index_path(tmp_path / "locked", monkeypatch)
        result = run_worker("x", "compliance")
        assert result["status"] == "unavailable" and "locked" in result["reason"]
    finally:
        holder.kill()
        holder.wait()
