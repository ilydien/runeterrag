"""Jawaban definisi keyword dari glosarium resmi.

Modul ini sengaja deterministik. Definisi tidak dibuat oleh LLM; teks diambil
dari ``data/globals-en_us.json`` agar tidak berhalusinasi.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from src.common import config
from src.common.text import normalize_name

_DEFINITION_RE = re.compile(
    r"\b(?:apa\s+itu|apakah|what\s+is|jelaskan|definisi|arti)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _definitions() -> dict[str, dict[str, str]]:
    try:
        payload = json.loads(config.GLOBALS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    result: dict[str, dict[str, str]] = {}
    for item in payload.get("keywords") or []:
        name = str(item.get("name") or "").strip()
        description = str(item.get("description") or "").strip()
        if name and description and name != "Missing Translation":
            result[normalize_name(name)] = {"name": name, "description": description}
    return result


def find_definition(query: str) -> dict[str, str] | None:
    normalized = normalize_name(query)
    if not normalized:
        return None
    definitions = _definitions()
    if normalized in definitions:
        return definitions[normalized]
    if not _DEFINITION_RE.search(query):
        return None
    for key in sorted(definitions, key=len, reverse=True):
        if f" {key} " in f" {normalized} ":
            return definitions[key]
    return None


def definition_answer(query: str) -> str | None:
    entry = find_definition(query)
    if not entry:
        return None
    return (
        f"{entry['name']} adalah keyword. Aturannya: "
        f"\"{entry['description']}\""
    )


def definition_payload(query: str) -> dict[str, Any] | None:
    entry = find_definition(query)
    if not entry:
        return None
    return {
        "keyword": entry["name"],
        "description": entry["description"],
        "answer": definition_answer(query),
    }
