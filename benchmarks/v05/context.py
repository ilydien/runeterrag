"""Konteks anotasi v0.5: kriteria, definisi mekanik, dan payload kartu."""

from __future__ import annotations

import json
from typing import Any

from benchmarks.v05.mechanics import mechanics_context
from benchmarks.v05.specs import SemanticSpec


def annotation_context(spec: SemanticSpec) -> dict[str, Any]:
    return {
        "query_id": spec.spec_id,
        "pair_id": spec.pair_id,
        "query": spec.query,
        "inclusion_criteria": spec.inclusion,
        "exclusion_criteria": spec.exclusion,
        "mechanics": mechanics_context(spec.mechanics),
        "operational_limits": list(spec.operational_limits),
    }


def card_payload(card: dict[str, Any], index: int) -> dict[str, Any]:
    """Payload kartu tanpa truncation teks efek maupun level up."""
    payload = {
        "i": index,
        "card_code": card.get("cardCode"),
        "name": card.get("name"),
        "type": card.get("type"),
        "supertype": card.get("supertype"),
        "cost": card.get("cost"),
        "regions": card.get("regions") or [],
        "keywords": card.get("keywords") or [],
        "text": card.get("descriptionRaw") or "",
        "level_up": card.get("levelupDescriptionRaw") or "",
    }
    return payload


def negative_audit_indices(cards: list[dict[str, Any]], spec: SemanticSpec) -> list[int]:
    cues = tuple(cue.lower() for cue in spec.audit_cues)
    if not cues:
        return []
    result: list[int] = []
    for index, card in enumerate(cards):
        text = (
            (card.get("descriptionRaw") or "")
            + " "
            + (card.get("levelupDescriptionRaw") or "")
        ).lower()
        if any(cue in text for cue in cues):
            result.append(index)
    return result


def build_user_message(
    spec: SemanticSpec,
    cards: list[dict[str, Any]],
    *,
    batch_index: int,
) -> str:
    context = annotation_context(spec)
    audit = negative_audit_indices(cards, spec)
    payload = {
        "batch_index": batch_index,
        "information_need": context["query"],
        "inclusion_criteria": context["inclusion_criteria"],
        "exclusion_criteria": context["exclusion_criteria"],
        "mechanics": context["mechanics"],
        "operational_limits": context["operational_limits"],
        "negative_audit_candidate_indices": audit,
        "cards": [card_payload(card, index) for index, card in enumerate(cards)],
    }
    return (
        "Assess every card below. Use only the supplied information.\n"
        "Return JSON exactly in this shape:\n"
        '{"judgments":[{"i":0,"r":0},{"i":1,"r":1,"reason":"..."}]}\n'
        "Rules for the response:\n"
        "- Every card index must appear exactly once.\n"
        "- r must be 0 or 1.\n"
        "- Every positive judgment needs a short reason grounded in the card text.\n"
        "- A negative reason is required only for indices listed in "
        "negative_audit_candidate_indices.\n"
        "- Do not add or omit indices.\n\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
