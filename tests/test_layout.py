"""Layout and ADK .env discovery. No network, no LLM."""

from pathlib import Path

from google.adk.cli.utils.envs import _walk_to_root_until_found

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agents" / "kyc_agent"


def test_agents_dir_holds_only_the_kyc_agent():
    # `adk web agents` lists every folder here, so nothing else may sit next to kyc_agent.
    folders = [p.name for p in (ROOT / "agents").iterdir() if p.is_dir() and p.name != "__pycache__"]
    assert folders == ["kyc_agent"]


def test_agent_package_layout():
    assert (AGENT_DIR / "__init__.py").is_file()
    assert (AGENT_DIR / "tools").is_dir()
    assert (AGENT_DIR / "data").is_dir()


def test_adk_walks_up_to_a_root_env(tmp_path):
    (tmp_path / ".env").write_text("X=1\n")
    agent = tmp_path / "agents" / "kyc_agent"
    agent.mkdir(parents=True)
    assert _walk_to_root_until_found(str(agent), ".env") == str(tmp_path / ".env")


def test_adk_finds_this_projects_root_env():
    # Only checks the path, never reads the file.
    if not (ROOT / ".env").is_file():
        import pytest

        pytest.skip("no local .env")
    assert _walk_to_root_until_found(str(AGENT_DIR), ".env") == str(ROOT / ".env")


def test_env_example_has_names_only():
    names = {
        "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_API_KEY", "KYC_MODEL", "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL", "BANK_KB_PATH", "KYC_FALLBACK_MODEL",
    }
    lines = [
        line for line in (ROOT / ".env.example").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert {line.split("=")[0] for line in lines} == names
    assert all(line.endswith("=") for line in lines)


def test_pre_commit_hook_runs_pytest_and_blocks_on_failure():
    import os

    hook = ROOT / ".githooks" / "pre-commit"
    assert hook.exists() and os.access(hook, os.X_OK)
    text = hook.read_text()
    assert "uv run pytest -q" in text and "exit 1" in text
