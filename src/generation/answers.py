"""Kontrak jawaban generation yang dipakai benchmark dan UI."""

from __future__ import annotations

from typing import Any

REFUSAL_MARKERS = (
    "bukti tidak cukup",
    "tidak dapat diverifikasi",
    "tidak dapat memastikan",
    "tidak mencantumkan informasi",
    "tidak memuat informasi",
)


def fallback_answer(cards: list[dict[str, Any]]) -> str:
    if not cards:
        return "Bukti tidak cukup."
    return "Kandidat hasil retrieval (belum diverifikasi generator): " + ", ".join(
        f"{card.get('name')} ({card.get('cardCode')})" for card in cards
    ) + "."


def response_status(answer: str, *, fallback_used: bool) -> str:
    if fallback_used:
        return "fallback"
    normalized = answer.strip().lower()
    if any(marker in normalized for marker in REFUSAL_MARKERS):
        return "refusal"
    return "normal"
