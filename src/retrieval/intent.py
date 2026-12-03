"""Intent/filter sederhana dari pertanyaan bahasa alami.

Modul ini bukan parser bahasa alami penuh. Tujuannya hanya menangkap sinyal
struktural yang sudah tersedia di graph: region, keyword, tipe, dan batas biaya.
Sisanya tetap ditangani vector retrieval.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import lru_cache
from typing import Any

from src.common import config
from src.common.text import normalize_name

_COST_RE = re.compile(
    r"(?:cost|mana|biaya)\s*(?:<=|≤|<|max|maks|maksimal)?\s*(\d+)",
    re.IGNORECASE,
)
_COST_RE_ALT = re.compile(r"(\d+)\s*(?:cost|mana|biaya)", re.IGNORECASE)

_TYPE_MAP = {
    "champion": ("supertype", "Champion"),
    "unit": ("type", "Unit"),
    "follower": ("type", "Unit"),
    "spell": ("type", "Spell"),
    "landmark": ("type", "Landmark"),
    "equipment": ("type", "Equipment"),
    "ability": ("type", "Ability"),
}


def _contains_phrase(haystack: str, phrase: str) -> bool:
    needle = normalize_name(phrase)
    return bool(needle) and f" {needle} " in f" {haystack} "


@lru_cache(maxsize=1)
def _globals() -> dict[str, Any]:
    try:
        with config.GLOBALS_FILE.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _region_names() -> tuple[str, ...]:
    names = {
        str(item.get("name") or "")
        for item in _globals().get("regions", [])
        if item.get("name")
    }
    return tuple(sorted(names, key=len, reverse=True))


@lru_cache(maxsize=1)
def _keyword_names() -> tuple[str, ...]:
    regions = {normalize_name(name) for name in _region_names()}
    names = {
        str(item.get("name") or "")
        for item in _globals().get("keywords", [])
        if item.get("name")
        and str(item.get("name")) != "Missing Translation"
        and normalize_name(str(item.get("name"))) not in regions
    }
    return tuple(sorted(names, key=len, reverse=True))


def parse_query_filters(query: str) -> dict[str, Any]:
    normalized = normalize_name(query)
    filters: dict[str, Any] = {}

    for region in _region_names():
        if _contains_phrase(normalized, region):
            filters["region"] = region
            break

    for keyword in _keyword_names():
        if _contains_phrase(normalized, keyword):
            filters["keyword"] = keyword
            break

    for word, (field, value) in _TYPE_MAP.items():
        if re.search(rf"\b{re.escape(word)}\b", normalized):
            filters[field] = value
            break

    cost_match = _COST_RE.search(query) or _COST_RE_ALT.search(query)
    if cost_match:
        filters["max_cost"] = int(cost_match.group(1))

    return filters


@lru_cache(maxsize=1)
def _cards() -> list[dict[str, Any]]:
    path = config.PROCESSED_DIR / "cards.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@lru_cache(maxsize=1)
def _card_lookup() -> dict[str, list[dict[str, Any]]]:
    lookup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for card in _cards():
        name = normalize_name(str(card.get("name") or ""))
        if name:
            lookup[name].append(card)
    return dict(lookup)


def resolve_card_name(name: str, *, prefer_base_champion: bool = False) -> str | None:
    key = normalize_name(name)
    if not key:
        return None
    candidates = _card_lookup().get(key, [])
    if not candidates:
        return None
    if prefer_base_champion:
        champions = [
            card
            for card in candidates
            if card.get("supertype") == "Champion"
            and card.get("type") == "Unit"
            and not re.search(r"T\d+$", str(card.get("cardCode")))
        ]
        if champions:
            candidates = champions
    collectible = [card for card in candidates if card.get("collectible")]
    if collectible:
        candidates = collectible
    candidates = sorted(
        candidates,
        key=lambda card: (
            bool(re.search(r"T\d+$", str(card.get("cardCode")))),
            str(card.get("cardCode")),
        ),
    )
    return str(candidates[0].get("cardCode") or "") or None


_TARGET_RE = re.compile(
    r"(?:menyebut|references?|mentions?|menghasilkan|membuat|menciptakan|creates?)\s+(.+)$",
    re.IGNORECASE,
)
_LEVEL_RE = re.compile(
    r"(?:level\s*2|level\s*up|naik\s*level)\s*(?:dari|of)?\s+(.+)$",
    re.IGNORECASE,
)
_LEVEL_REVERSE_RE = re.compile(
    r"^(.+?)\s+level\s*(?:2|up)$",
    re.IGNORECASE,
)
_CHAMPION_SPELL_RE = re.compile(
    r"(?:spell\s*champion|champion\s*spell)\s*(?:dari|of)?\s+(.+)$",
    re.IGNORECASE,
)
_CHAMPION_SPELL_REVERSE_RE = re.compile(
    r"^(.+?)\s+(?:spell\s*champion|champion\s*spell)$",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_RE = re.compile(
    r"\b(counter|win\s*rate|meta|deck\s*terbaik|sinergi\s*tersembunyi|expert|matchup)\b",
    re.IGNORECASE,
)
_SEMANTIC_EFFECT_RE = re.compile(
    r"\b(frostbite|membekukan|stun|draw|menarik|summon|memanggil|barrier|damage|heal|buff)\b",
    re.IGNORECASE,
)


def _clean_target(value: str) -> str:
    return value.strip().strip(" ?!.,;:")


def classify_intent(
    query: str,
    explicit_filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Klasifikasi intent sederhana untuk routing retrieval.

    Hasil berisi intent, filters, target card (jika ada), dan query semantik.
    Aturan ini deterministik dan bisa dipakai tanpa LLM.
    """
    filters = {**parse_query_filters(query), **(explicit_filters or {})}
    normalized = normalize_name(query)
    result: dict[str, Any] = {
        "intent": "semantic",
        "filters": filters,
        "target_name": None,
        "target_code": None,
        "semantic_query": query,
    }

    if _OUT_OF_SCOPE_RE.search(query):
        result["intent"] = "out_of_scope"
        return result

    target_match = _TARGET_RE.search(_clean_target(query))
    if target_match:
        target_name = _clean_target(target_match.group(1))
        target_code = resolve_card_name(target_name)
        if target_code:
            result.update(
                intent="references",
                target_name=target_name,
                target_code=target_code,
                filters={},
            )
            return result

    reverse_level = _LEVEL_REVERSE_RE.search(_clean_target(query))
    if reverse_level:
        target_name = _clean_target(reverse_level.group(1))
        target_code = resolve_card_name(target_name, prefer_base_champion=True)
        if target_code:
            result.update(
                intent="level_up",
                target_name=target_name,
                target_code=target_code,
                filters={},
            )
            return result

    level_match = _LEVEL_RE.search(_clean_target(query))
    if level_match:
        target_name = _clean_target(level_match.group(1))
        target_code = resolve_card_name(target_name, prefer_base_champion=True)
        if target_code:
            result.update(
                intent="level_up",
                target_name=target_name,
                target_code=target_code,
                filters={},
            )
            return result

    reverse_spell = _CHAMPION_SPELL_REVERSE_RE.search(_clean_target(query))
    if reverse_spell:
        target_name = _clean_target(reverse_spell.group(1))
        target_code = resolve_card_name(target_name, prefer_base_champion=True)
        if target_code:
            result.update(
                intent="champion_spell",
                target_name=target_name,
                target_code=target_code,
                filters={},
            )
            return result

    spell_match = _CHAMPION_SPELL_RE.search(_clean_target(query))
    if spell_match:
        target_name = _clean_target(spell_match.group(1))
        target_code = resolve_card_name(target_name, prefer_base_champion=True)
        if target_code:
            result.update(
                intent="champion_spell",
                target_name=target_name,
                target_code=target_code,
                filters={},
            )
            return result

    if filters:
        explicit_keyword = bool(re.search(r"\bkeyword\b", normalized))
        if explicit_keyword:
            result["intent"] = "structured"
            return result
        if _SEMANTIC_EFFECT_RE.search(query):
            structured_filters = {
                key: value for key, value in filters.items() if key != "keyword"
            }
            if not structured_filters:
                # "kartu yang membuat musuh stun" bukan filter keyword Stun.
                result["filters"] = {}
                result["intent"] = "semantic"
                return result
            result["intent"] = "mixed"
            result["filters"] = structured_filters
            return result
        result["intent"] = "structured"
        return result

    if _SEMANTIC_EFFECT_RE.search(query):
        result["intent"] = "semantic"
        return result

    # Nama kartu yang berdiri sendiri tetap dianggap semantic, tetapi graph
    # text search bisa ikut memberi kandidat.
    return result
