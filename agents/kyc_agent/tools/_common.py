"""Shared helpers: mock-data loading and name normalisation. Not an agent tool."""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Legal-form words carry no identity. "Orlak Maritime Holdings Ltd" and "Orlak Maritime Holdings"
# are the same name for screening purposes.
LEGAL_SUFFIXES = {
    "ltd", "limited", "llp", "llc", "gmbh", "sa", "ag", "plc", "inc", "corp", "co", "jsc", "bv",
}


@lru_cache
def load_json(name: str) -> dict:
    """Read one mock-data file. Cached: the files never change while the agent runs."""
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def normalize_name(name: str) -> str:
    """Lowercase, drop accents and punctuation, drop legal-form words."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = text.replace("&", " and ")
    tokens = re.sub(r"[^a-z0-9]+", " ", text).split()
    kept = [t for t in tokens if t not in LEGAL_SUFFIXES]
    return " ".join(kept or tokens)


def jurisdiction_risk(country: str) -> dict | None:
    """The high-risk entry for a country, or None if it is not on the list."""
    for item in load_json("high_risk_jurisdictions.json")["jurisdictions"]:
        if item["country"].casefold() == country.casefold():
            return item
    return None
