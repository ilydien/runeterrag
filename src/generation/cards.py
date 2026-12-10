"""Jawaban detail kartu tanpa retrieval umum.

Dipakai untuk pertanyaan seperti "apa itu Elegant Edge", "jelaskan Zoe", atau
"kartu Zoe". Nama kartu diresolusi dari korpus, bukan dari vector search.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from src.common import config
from src.common.text import normalize_name

_PREFIX_RE = re.compile(
    r"^(?:(?:apa\s+itu|apakah|what\s+is|jelaskan|definisi|arti|tentang|kartu|card)\s+)+",
    re.IGNORECASE,
)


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


def load_cards() -> list[dict[str, Any]]:
    """Semua kartu processed; dipakai retriever evaluated untuk hydration."""
    return list(_cards())


@lru_cache(maxsize=1)
def cards_by_code() -> dict[str, dict[str, Any]]:
    return {
        str(card["cardCode"]): card
        for card in _cards()
        if card.get("cardCode")
    }


def card_by_code(code: str) -> dict[str, Any] | None:
    return cards_by_code().get(str(code))


def _target_name(query: str) -> str:
    text = query.strip().strip(" ?!.,;:")
    text = _PREFIX_RE.sub("", text)
    return text.strip().strip(" ?!.,;:")


@lru_cache(maxsize=1)
def _by_name() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for card in _cards():
        key = normalize_name(str(card.get("name") or ""))
        if key:
            grouped.setdefault(key, []).append(card)
    return grouped


def card_group(query: str) -> list[dict[str, Any]]:
    key = normalize_name(_target_name(query))
    if not key:
        return []
    cards = _by_name().get(key, [])
    return sorted(
        cards,
        key=lambda card: (
            bool(re.search(r"T\d+$", str(card.get("cardCode")))),
            str(card.get("cardCode")),
        ),
    )


def _one_line(card: dict[str, Any]) -> str:
    code = card.get("cardCode") or "?"
    name = card.get("name") or "Kartu"
    card_type = card.get("type") or "kartu"
    regions = ", ".join(card.get("regions") or []) or "Netral"
    cost = card.get("cost")
    parts = [f"{name} ({code}) adalah {card_type} dari {regions}."]
    if cost is not None:
        if card_type == "Unit":
            parts.append(
                f"Cost {cost}, {card.get('attack', 0)} ATK / {card.get('health', 0)} HP."
            )
        else:
            parts.append(f"Cost {cost}.")
    keywords = [str(item) for item in card.get("keywords") or [] if item]
    if keywords:
        parts.append(f"Keyword: {', '.join(keywords)}.")
    text = str(card.get("descriptionRaw") or "").strip()
    if text:
        parts.append(f"Teks: {text}")
    levelup = str(card.get("levelupDescriptionRaw") or "").strip()
    if levelup:
        parts.append(f"Level up: {levelup}")
    return " ".join(parts)


def card_detail_payload(query: str) -> dict[str, Any] | None:
    cards = card_group(query)
    if not cards:
        return None
    answer = " ".join(_one_line(card) for card in cards[:2])
    return {"cards": cards[:2], "answer": answer}
