"""Query understanding: pertanyaan bebas -> filter terstruktur via LLM.

LLM hanya menerjemahkan bahasa menjadi rencana query. Eksekusi tetap dilakukan
graph/vector secara deterministik; validator membuang key/nilai yang tidak ada
di data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from src.common import config
from src.common.llm import chat_json
from src.common.text import normalize_name

INTENTS = ("list", "definition", "comparison", "relation", "aggregate")

_ENUM_FILTERS = {
    "type": "types",
    "supertype": "supertypes",
    "region": "regions",
    "keyword": "keywords_list",
    "subtype": "subtypes",
    "format": "formats",
    "set": "sets",
    "rarity": "rarities",
    "spell_speed": "spell_speeds",
}

_INT_FILTERS = {
    "min_cost": (0, 17),
    "max_cost": (0, 17),
    "min_attack": (0, 30),
    "max_attack": (0, 30),
    "min_health": (0, 30),
    "max_health": (0, 30),
}

_BOOL_FILTERS = ("collectible", "has_text", "is_base_champion")

_ALLOWED_FILTERS = set(_ENUM_FILTERS) | set(_INT_FILTERS) | set(_BOOL_FILTERS) | {"text"}

_SYSTEM = """Anda adalah perencana query untuk database kartu Legends of Runeterra.
Ubah pertanyaan user menjadi rencana query JSON. JANGAN menjawab pertanyaannya.

Filter yang diizinkan (jangan mengarang key lain):
- type: {types}
- supertype: {supertypes}
- region: {regions}
- keyword: {keywords}
- subtype: {subtypes}
- format: {formats}
- set: {sets}
- rarity: {rarities}
- spell_speed: {spell_speeds}
- min_cost / max_cost: 0-17
- min_attack / max_attack: 0-30 (Power = attack)
- min_health / max_health: 0-30
- collectible, has_text, is_base_champion: boolean
- text: potongan teks pencarian
- exclude_keywords: daftar keyword yang harus TIDAK dimiliki kartu

Kebijakan:
- "kartu" default collectible=true, kecuali user minta token/skill/non-collectible.
- "unit"/"spell"/"landmark"/"equipment"/"trap"/"ability" -> filter type.
- "champion" -> supertype=Champion. "level 1"/"base" -> is_base_champion=true.
- "murah" -> max_cost=2. "sedang" -> min_cost=3 dan max_cost=5. "mahal" -> min_cost=6.
- Pertanyaan "dapat memblok X": sertakan exclude_keywords ["Immobile", "Can't Block"].
- Turunkan filter dari definisi kandidat, bukan dari pengetahuan umum. Contoh:
  Fearsome "3 or more Power" -> min_attack=3; Brash "3 or more Health" -> min_health=3;
  Elusive "blocked by an Elusive unit" -> keyword=Elusive.
- Jika nama kartu ambigu (beberapa card_code) dan konteks tidak cukup, isi
  needs_clarification dan jangan menebak.
- Nilai enum harus persis dari daftar di atas. Jika tidak yakin, kosongkan.

Kandidat entity dari database (hanya ini yang diketahui):
{candidates}

Balas HANYA JSON dengan skema:
{{"intent": "list|definition|comparison|relation|aggregate",
  "filters": {{}},
  "exclude_keywords": [],
  "entities": [{{"kind": "card|keyword|vocab|region", "name": "...", "card_code": null}}],
  "assumptions": ["..."],
  "needs_clarification": null}}"""


@dataclass
class QueryPlan:
    intent: str = "list"
    filters: dict[str, Any] = field(default_factory=dict)
    exclude_keywords: list[str] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    needs_clarification: list[dict[str, Any]] | None = None


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, Any]:
    """Muat kamus entity + enum dari artefak ekstraksi."""
    processed = config.PROCESSED_DIR
    dims = [
        json.loads(line)
        for line in (processed / "dims.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cards = [
        json.loads(line)
        for line in (processed / "cards.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    aliases_path: Path = processed / "aliases.json"
    aliases = json.loads(aliases_path.read_text(encoding="utf-8"))

    def by_label(label: str) -> list[dict[str, Any]]:
        return [dim for dim in dims if dim["label"] == label]

    keywords = {dim["name"]: dim.get("props", {}).get("description", "") for dim in by_label("Keyword")}
    vocab = {dim["name"]: dim.get("props", {}).get("description", "") for dim in by_label("VocabTerm")}

    cards_by_code = {card.get("cardCode"): card for card in cards}

    def names(label: str) -> list[str]:
        return sorted(dim["name"] for dim in by_label(label))

    return {
        "keywords": keywords,
        "vocab": vocab,
        "cards_by_code": cards_by_code,
        "card_codes": set(cards_by_code),
        "keyword_aliases": aliases.get("keywords", {}),
        "vocab_aliases": aliases.get("vocab", {}),
        "region_aliases": aliases.get("regions", {}),
        "card_aliases": aliases.get("cards", {}),
        "types": sorted({card.get("type") for card in cards if card.get("type")}),
        "supertypes": sorted({card.get("supertype") for card in cards if card.get("supertype")}),
        "regions": names("Region"),
        "keywords_list": names("Keyword"),
        "subtypes": names("Subtype"),
        "formats": names("Format"),
        "sets": names("CardSet"),
        "rarities": names("Rarity"),
        "spell_speeds": names("SpellSpeed"),
    }


def _match_aliases(query: str, aliases: dict[str, Any], min_len: int = 3) -> list[tuple[int, Any]]:
    padded = f" {query} "
    hits = [
        (len(alias), canonical)
        for alias, canonical in aliases.items()
        if len(alias) >= min_len and f" {alias} " in padded
    ]
    return sorted(hits, reverse=True)


def build_candidates(query: str, catalog: dict[str, Any], limit: int = 30) -> list[dict[str, Any]]:
    """Ambil entity yang disebut/berkaitan dengan query, untuk grounding LLM."""
    normalized = normalize_name(query)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(item: dict[str, Any]) -> None:
        key = f"{item['kind']}:{item.get('card_code') or item.get('name')}"
        if key not in seen:
            seen.add(key)
            candidates.append(item)

    for _, name in _match_aliases(normalized, catalog["keyword_aliases"]):
        add({"kind": "keyword", "name": name, "description": catalog["keywords"].get(name, "")})

    for _, name in _match_aliases(normalized, catalog["vocab_aliases"]):
        add({"kind": "vocab", "name": name, "description": catalog["vocab"].get(name, "")})

    for _, region in _match_aliases(normalized, catalog["region_aliases"]):
        add({"kind": "region", "name": region})

    for _, codes in _match_aliases(normalized, catalog["card_aliases"]):
        for code in codes:
            card = catalog["cards_by_code"].get(code)
            if card:
                add(
                    {
                        "kind": "card",
                        "card_code": code,
                        "name": card.get("name"),
                        "type": card.get("type"),
                        "regions": card.get("regions") or [],
                        "cost": card.get("cost"),
                    }
                )

    return candidates[:limit]


def _canonical(value: Any, options: list[str]) -> str | None:
    if not isinstance(value, str):
        return None
    lookup = {option.lower(): option for option in options}
    return lookup.get(value.strip().lower())


def validate_plan(raw: dict[str, Any], catalog: dict[str, Any]) -> QueryPlan:
    """Buang key/nilai yang tidak ada di data dan clamp angka."""
    notes: list[str] = []
    plan = QueryPlan()

    intent = raw.get("intent")
    plan.intent = intent if intent in INTENTS else "list"

    for key, value in (raw.get("filters") or {}).items():
        if key not in _ALLOWED_FILTERS:
            notes.append(f"Filter tidak dikenal diabaikan: {key}")
            continue
        if key in _ENUM_FILTERS:
            series = catalog[_ENUM_FILTERS[key]]
            canonical = _canonical(value, series)
            if canonical is None:
                notes.append(f"Nilai {key}={value!r} tidak ada di data, diabaikan")
                continue
            plan.filters[key] = canonical
        elif key in _INT_FILTERS:
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                notes.append(f"Nilai {key} bukan angka, diabaikan")
                continue
            try:
                number = int(value)
            except (TypeError, ValueError):
                notes.append(f"Nilai {key} bukan angka, diabaikan")
                continue
            low, high = _INT_FILTERS[key]
            plan.filters[key] = max(low, min(high, number))
        elif key in _BOOL_FILTERS:
            if isinstance(value, bool):
                plan.filters[key] = value
            else:
                notes.append(f"Nilai {key} bukan boolean, diabaikan")
        elif key == "text" and isinstance(value, str) and value.strip():
            plan.filters[key] = value.strip()

    known_keywords = {name.lower(): name for name in catalog["keywords"]}
    excluded: list[str] = []
    for name in raw.get("exclude_keywords") or []:
        canonical = known_keywords.get(str(name).strip().lower())
        if canonical:
            excluded.append(canonical)
        else:
            notes.append(f"Keyword {name!r} tidak dikenal, diabaikan")
    plan.exclude_keywords = excluded

    for entity in raw.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        kind = entity.get("kind")
        if kind == "card":
            code = entity.get("card_code")
            if code in catalog["card_codes"]:
                plan.entities.append({"kind": "card", "card_code": code, "name": entity.get("name")})
            else:
                notes.append(f"card_code {code!r} tidak dikenal, diabaikan")
        elif kind in {"keyword", "vocab"}:
            series = catalog["keywords"] if kind == "keyword" else catalog["vocab"]
            canonical = _canonical(entity.get("name"), list(series))
            if canonical:
                plan.entities.append({"kind": kind, "name": canonical})

    plan.assumptions = [str(item) for item in (raw.get("assumptions") or [])] + notes

    clarification = raw.get("needs_clarification")
    if isinstance(clarification, list) and clarification:
        plan.needs_clarification = clarification

    return plan


def build_prompt(query: str, candidates: list[dict[str, Any]], catalog: dict[str, Any]) -> str:
    system = _SYSTEM.format(
        types=", ".join(catalog["types"]),
        supertypes=", ".join(catalog["supertypes"]),
        regions=", ".join(catalog["regions"]),
        keywords=", ".join(catalog["keywords_list"]),
        subtypes=", ".join(catalog["subtypes"]),
        formats=", ".join(catalog["formats"]),
        sets=", ".join(catalog["sets"]),
        rarities=", ".join(catalog["rarities"]),
        spell_speeds=", ".join(catalog["spell_speeds"]),
        candidates=json.dumps(candidates, ensure_ascii=False),
    )
    return f"{system}\n\nPertanyaan user: {query}"


def detect_ambiguity(
    query: str, plan: QueryPlan, catalog: dict[str, Any]
) -> None:
    """Minta klarifikasi bila nama kartu di query punya beberapa cardCode."""
    if plan.needs_clarification:
        return
    if any(
        entity.get("kind") == "card" and entity.get("card_code")
        for entity in plan.entities
    ):
        return
    if "is_base_champion" in plan.filters:
        return

    padded = f" {normalize_name(query)} "
    matches = [
        (len(alias), alias, codes)
        for alias, codes in catalog["card_aliases"].items()
        if len(alias) >= 3 and len(codes) > 1 and f" {alias} " in padded
    ]
    if not matches:
        return

    _, alias, codes = max(matches)
    options: list[dict[str, Any]] = []
    for code in codes[:5]:
        card = catalog["cards_by_code"].get(code, {})
        parts = [str(card.get("type") or "")] if card.get("type") else []
        if card.get("cost") is not None:
            parts.append(f"cost {card['cost']}")
        if card.get("regions"):
            parts.append(", ".join(card["regions"]))
        detail = " — " + ", ".join(parts) if parts else ""
        options.append(
            {
                "label": f"{card.get('name') or alias} ({code}){detail}",
                "card_code": code,
            }
        )

    plan.needs_clarification = [
        {
            "question": f"Nama '{alias}' punya {len(codes)} versi. Pilih yang mana?",
            "options": options,
        }
    ]


def extract_plan(
    query: str,
    *,
    chat: Callable[[str, str], dict[str, Any]] | None = None,
    catalog: dict[str, Any] | None = None,
) -> QueryPlan:
    """Ubah pertanyaan menjadi QueryPlan; raise LLMError kalau LLM gagal."""
    catalog = catalog or load_catalog()
    candidates = build_candidates(query, catalog)
    prompt = build_prompt(query, candidates, catalog)
    plan = validate_plan((chat or chat_json)(prompt, query), catalog)
    detect_ambiguity(query, plan, catalog)
    return plan
