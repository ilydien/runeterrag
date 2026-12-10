"""Definisi mekanisme dari globals Data Dragon.

Sumber tunggal: ``data/globals-en_us.json``. Mekanisme yang tidak punya entri
resmi dilaporkan sebagai ``missing`` dan tidak diberi definisi karangan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GLOBALS_PATH = ROOT / "data" / "globals-en_us.json"

# Nama mekanik pada spesifikasi -> (koleksi, nama entri). Alias hanya dipakai
# bila entri eksplisit tidak ada; hasilnya ditandai partial.
ALIASES: dict[str, tuple[str, str]] = {
    "Kill": ("vocabTerms", "Slay"),
    "Spell Copy": ("vocabTerms", "Recast"),
}

MISSING = {"Draw", "Summon", "Revive", "Free Attack", "Discard", "Copy"}


@dataclass(frozen=True)
class Mechanic:
    name: str
    definition: str | None
    source: str
    availability: str

    def as_dict(self) -> dict[str, str | None]:
        return {
            "mechanic": self.name,
            "definition": self.definition,
            "source": self.source,
            "availability": self.availability,
        }


def _load() -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    if not GLOBALS_PATH.exists():
        return {}, {}
    data = json.loads(GLOBALS_PATH.read_text(encoding="utf-8"))
    keywords = {str(item.get("name")): item for item in data.get("keywords") or []}
    vocab = {str(item.get("name")): item for item in data.get("vocabTerms") or []}
    return keywords, vocab


KEYWORDS, VOCAB = _load()


def lookup(name: str) -> Mechanic:
    for collection, label in (("keywords", "keywords"), ("vocabTerms", "vocabTerms")):
        pool = KEYWORDS if collection == "keywords" else VOCAB
        if name in pool:
            item = pool[name]
            return Mechanic(
                name=name,
                definition=str(item.get("description") or "") or None,
                source=f"data/globals-en_us.json#{label}/{name}",
                availability="available",
            )
    if name in ALIASES:
        collection, alias = ALIASES[name]
        pool = KEYWORDS if collection == "keywords" else VOCAB
        item = pool.get(alias)
        if item:
            return Mechanic(
                name=name,
                definition=str(item.get("description") or "") or None,
                source=f"data/globals-en_us.json#{collection}/{alias}",
                availability="partial",
            )
    return Mechanic(
        name=name,
        definition=None,
        source="data/globals-en_us.json",
        availability="missing",
    )


def mechanics_context(names: tuple[str, ...] | list[str]) -> list[dict[str, str | None]]:
    return [lookup(str(name)).as_dict() for name in names]
