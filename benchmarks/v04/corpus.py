"""Korpus dan referensi independen untuk benchmark v0.4.

Modul ini hanya membaca artefak hasil ekstraksi Data Dragon:
``data/processed/cards.jsonl`` dan ``data/processed/edges.jsonl``.
Tidak memanggil Neo4j, Qdrant, atau retriever apa pun.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
CARDS_PATH = PROCESSED / "cards.jsonl"
EDGES_PATH = PROCESSED / "edges.jsonl"
GLOBALS_PATH = ROOT / "data" / "globals-en_us.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _globals_values() -> dict[str, list[str]]:
    result: dict[str, list[str]] = {
        "regions": [],
        "keywords": [],
        "subtypes": [],
        "formats": [],
        "rarities": [],
        "spellSpeeds": [],
    }
    if not GLOBALS_PATH.exists():
        return result
    data = json.loads(GLOBALS_PATH.read_text(encoding="utf-8"))
    for key, source in (
        ("regions", "regions"),
        ("keywords", "keywords"),
        ("subtypes", "subtypes"),
        ("formats", "formats"),
        ("rarities", "rarities"),
        ("spellSpeeds", "spellSpeeds"),
    ):
        values = []
        for item in data.get(source) or []:
            if isinstance(item, dict) and item.get("name"):
                name = str(item["name"])
                if name != "Missing Translation":
                    values.append(name)
        result[key] = sorted(set(values))
    return result


@dataclass
class Corpus:
    cards: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    globals: dict[str, list[str]] = field(default_factory=dict)
    by_code: dict[str, dict[str, Any]] = field(init=False)
    name_to_codes: dict[str, list[str]] = field(init=False)
    out_edges: dict[str, list[dict[str, Any]]] = field(init=False)
    in_edges: dict[str, list[dict[str, Any]]] = field(init=False)

    def __post_init__(self) -> None:
        self.by_code = {c["cardCode"]: c for c in self.cards if c.get("cardCode")}
        self.name_to_codes = defaultdict(list)
        for card in self.cards:
            if card.get("name") and card.get("cardCode"):
                self.name_to_codes[str(card["name"])].append(str(card["cardCode"]))
        self.out_edges = defaultdict(list)
        self.in_edges = defaultdict(list)
        for edge in self.edges:
            src = str(edge.get("srcKey") or "")
            dst = str(edge.get("dstKey") or "")
            if src:
                self.out_edges[src].append(edge)
            if dst:
                self.in_edges[dst].append(edge)

    def card(self, code: str) -> dict[str, Any]:
        return self.by_code.get(code, {})

    def name_codes(self, name: str) -> list[str]:
        return sorted(self.name_to_codes.get(name, []))

    def filter_cards(self, filters: dict[str, Any]) -> list[dict[str, Any]]:
        result = []
        for card in self.cards:
            if not matches_filters(card, filters):
                continue
            result.append(card)
        return result

    def relation_targets(self, code: str, role: str) -> list[str]:
        targets = []
        for edge in self.out_edges.get(code, []):
            if edge.get("rel") != "ASSOCIATED_WITH":
                continue
            props = edge.get("props") or {}
            if str(props.get("role") or "") == role:
                target = str(edge.get("dstKey") or "")
                if target:
                    targets.append(target)
        return sorted(set(targets))

    def references_to(self, code: str) -> list[str]:
        sources = []
        for edge in self.in_edges.get(code, []):
            if edge.get("rel") != "REFERENCES":
                continue
            source = str(edge.get("srcKey") or "")
            if source:
                sources.append(source)
        return sorted(set(sources))

    def multi_hop_reference_sources(self, seed: str, role: str) -> list[str]:
        sources: set[str] = set()
        for target in self.relation_targets(seed, role):
            sources.update(self.references_to(target))
        return sorted(sources)

    def sample_cards(self, n: int, *, seed: int = 7) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        pool = [c for c in self.cards if c.get("collectible") and c.get("descriptionRaw")]
        rng.shuffle(pool)
        return pool[:n]

    def sample_edges(self, n: int, *, seed: int = 11) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        pool = [e for e in self.edges if e.get("rel") in {"ASSOCIATED_WITH", "REFERENCES"}]
        rng.shuffle(pool)
        return pool[:n]

    def compact_card(self, card: dict[str, Any], *, text_limit: int = 260) -> dict[str, Any]:
        return {
            "card_code": card.get("cardCode"),
            "name": card.get("name"),
            "type": card.get("type"),
            "supertype": card.get("supertype"),
            "cost": card.get("cost"),
            "regions": card.get("regions") or [],
            "keywords": card.get("keywords") or [],
            "rarity": card.get("rarity"),
            "description": (card.get("descriptionRaw") or "")[:text_limit],
        }

    def compact_edge(self, edge: dict[str, Any]) -> dict[str, Any]:
        src = self.card(str(edge.get("srcKey") or ""))
        dst = self.card(str(edge.get("dstKey") or ""))
        return {
            "source": {
                "card_code": src.get("cardCode") or edge.get("srcKey"),
                "name": src.get("name") or edge.get("srcKey"),
            },
            "relation": edge.get("rel"),
            "role": (edge.get("props") or {}).get("role"),
            "target": {
                "card_code": dst.get("cardCode") or edge.get("dstKey"),
                "name": dst.get("name") or edge.get("dstKey"),
            },
        }

    def card_text(self, card: dict[str, Any]) -> str:
        parts = [
            f"name: {card.get('name')}",
            f"type: {card.get('type')}",
            f"regions: {', '.join(card.get('regions') or [])}",
            f"cost: {card.get('cost')}",
            f"keywords: {', '.join(card.get('keywords') or [])}",
            f"text: {card.get('descriptionRaw') or ''}",
        ]
        if card.get("levelupDescriptionRaw"):
            parts.append(f"level up: {card.get('levelupDescriptionRaw')}")
        return "\n".join(parts)


def matches_filters(card: dict[str, Any], filters: dict[str, Any]) -> bool:
    if filters.get("region") and filters["region"] not in (card.get("regions") or []):
        return False
    if filters.get("type") and card.get("type") != filters["type"]:
        return False
    if filters.get("supertype") and card.get("supertype") != filters["supertype"]:
        return False
    if filters.get("keyword") and filters["keyword"] not in (card.get("keywords") or []):
        return False
    if filters.get("subtype") and filters["subtype"] not in (card.get("subtypes") or []):
        return False
    if filters.get("format") and filters["format"] not in (card.get("formats") or []):
        return False
    if filters.get("rarity") and card.get("rarity") != filters["rarity"]:
        return False
    if filters.get("spell_speed") and card.get("spellSpeed") != filters["spell_speed"]:
        return False
    if filters.get("set") and card.get("setRef") != filters["set"]:
        return False
    if filters.get("collectible") is not None and bool(card.get("collectible")) != bool(filters["collectible"]):
        return False
    for key, field, op in (
        ("min_cost", "cost", "ge"),
        ("max_cost", "cost", "le"),
        ("min_attack", "attack", "ge"),
        ("max_attack", "attack", "le"),
        ("min_health", "health", "ge"),
        ("max_health", "health", "le"),
    ):
        if key not in filters:
            continue
        value = card.get(field)
        if value is None:
            return False
        try:
            value = int(value)
            limit = int(filters[key])
        except (TypeError, ValueError):
            return False
        if op == "ge" and value < limit:
            return False
        if op == "le" and value > limit:
            return False
    return True


def load_corpus() -> Corpus:
    cards = read_jsonl(CARDS_PATH)
    edges = read_jsonl(EDGES_PATH)
    return Corpus(cards=cards, edges=edges, globals=_globals_values())
