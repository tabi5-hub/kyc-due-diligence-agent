"""Test setup. Takes ONLY BANK_KB_PATH from the root .env (for the integration tests).

Other .env values (API keys, Langfuse) are deliberately not loaded, so no test can call an
LLM or send a trace by accident.
"""

import os
from pathlib import Path

from dotenv import dotenv_values

_ENV = Path(__file__).resolve().parents[1] / ".env"
try:
    _kb = dotenv_values(_ENV).get("BANK_KB_PATH")
except OSError:
    _kb = None
if _kb:
    os.environ.setdefault("BANK_KB_PATH", _kb)
