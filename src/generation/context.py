"""Serialisasi context canonical untuk generation dan evaluasi RAGAS.

Satu kartu direpresentasikan satu kali, tanpa truncation, memakai field dari
processed corpus. Serializer yang sama dipakai untuk membangun prompt
generation dan untuk menyimpan ``generation_contexts`` yang nanti dibaca
RAGAS. Dengan begitu evaluasi tidak merekonstruksi context secara terpisah.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any, Iterable

from src.common import config

CONTEXT_SCHEMA_VERSION = "context-v2"
CONTEXT_SEPARATOR = "\n"


@lru_cache(maxsize=1)
def _global_set_names() -> dict[str, str]:
    """Map setRef -> display name dari Data Dragon globals bila tersedia."""
    try:
        data = json.loads(config.GLOBALS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - corpus bisa sudah membawa setDisplayName
        return {}
    result: dict[str, str] = {}
    for item in data.get("sets") or []:
        if not isinstance(item, dict):
            continue
        ref = item.get("nameRef")
        name = item.get("name")
        if ref and name and name != "Missing Translation":
            result[str(ref)] = str(name)
    return result


def set_display_name(card: dict[str, Any]) -> str | None:
    name = card.get("setDisplayName")
    if name:
        return str(name)
    set_ref = card.get("set")
    if not set_ref:
        return None
    return _global_set_names().get(str(set_ref))


def _join(values: Any) -> str | None:
    if not isinstance(values, (list, tuple)):
        return None
    cleaned = [str(value) for value in values if str(value).strip()]
    return ", ".join(cleaned) if cleaned else None


def _stat_text(card: dict[str, Any]) -> str | None:
    attack = card.get("attack")
    health = card.get("health")
    if attack is None and health is None:
        return None
    # Nilai nol adalah informasi nyata untuk Unit, jadi jangan dibuang.
    if str(card.get("type") or "").lower() == "unit" or attack or health:
        return f"{0 if attack is None else attack}/{0 if health is None else health}"
    return None


def relation_evidence_line(evidence: dict[str, Any]) -> str:
    """Representasi satu edge/path yang benar-benar berasal dari graph."""
    source = evidence.get("source") or {}
    target = evidence.get("target") or {}
    edge_type = evidence.get("type") or evidence.get("rel") or "RELATED_TO"
    role = evidence.get("role")
    source_code = source.get("cardCode") or evidence.get("source_card_code") or "?"
    target_code = target.get("cardCode") or evidence.get("target_card_code") or "?"
    source_name = source.get("name") or evidence.get("source_name") or "?"
    target_name = target.get("name") or evidence.get("target_name") or "?"
    label = f"{edge_type}" + (f" [role={role}]" if role else "")
    lines = [
        f"{source_name} ({source_code})",
        f"  -- {label} -->",
        f"{target_name} ({target_code})",
    ]
    path = evidence.get("path")
    if path:
        lines.append("  path=" + " -> ".join(str(item) for item in path))
    edges = evidence.get("edges") or []
    if edges:
        lines.append("  path_edges:")
        for edge in edges:
            edge_source = edge.get("source") or {}
            edge_target = edge.get("target") or {}
            edge_label = str(edge.get("type") or "RELATED_TO")
            role = edge.get("role")
            if role:
                edge_label += f" [role={role}]"
            lines.append(
                f"    {edge_source.get('cardCode') or '?'} -- {edge_label} --> "
                f"{edge_target.get('cardCode') or '?'}"
            )
    return "\n".join(lines)


def format_relation_evidence(
    evidence: Iterable[dict[str, Any]] | None,
) -> str:
    items = [item for item in (evidence or []) if item]
    if not items:
        return ""
    blocks = [relation_evidence_line(item) for item in items]
    return (
        "Graph relation evidence (direct/retrieved edges, bukan execution path):\n"
        + "\n\n".join(blocks)
    )


def serialize_card(card: dict[str, Any]) -> str:
    """Satu baris context kartu; semua field yang tersedia dipertahankan."""
    code = card.get("cardCode") or card.get("card_code") or "?"
    parts = [f"{card.get('name')} ({code})"]
    if card.get("variant"):
        parts.append(f"variant={card['variant']}")
    if card.get("type"):
        parts.append(f"type={card['type']}")
    if card.get("supertype"):
        parts.append(f"supertype={card['supertype']}")
    regions = _join(card.get("regions"))
    if regions:
        parts.append(f"regions={regions}")
    if card.get("rarity"):
        parts.append(f"rarity={card['rarity']}")
    if card.get("set"):
        parts.append(f"set={card['set']}")
    set_name = set_display_name(card)
    if set_name:
        parts.append(f"set_name={set_name}")
    if card.get("cost") is not None:
        parts.append(f"cost={card['cost']}")
    stat = _stat_text(card)
    if stat:
        parts.append(f"stats={stat}")
    keywords = _join(card.get("keywords"))
    if keywords:
        parts.append(f"keywords={keywords}")
    subtypes = _join(card.get("subtypes"))
    if subtypes:
        parts.append(f"subtypes={subtypes}")
    formats = _join(card.get("formats"))
    if formats:
        parts.append(f"formats={formats}")
    if card.get("descriptionRaw"):
        parts.append(f"text={card['descriptionRaw']}")
    if card.get("levelupDescriptionRaw"):
        parts.append(f"levelup={card['levelupDescriptionRaw']}")
    if card.get("related"):
        related = "; ".join(
            f"{item.get('name')} ({item.get('cardCode') or item.get('card_code')})"
            for item in card["related"]
            if item.get("cardCode") or item.get("card_code")
        )
        if related:
            parts.append(f"related={related}")
    return " | ".join(parts)


def serialize_contexts(
    cards: list[dict[str, Any]],
    relation_evidence: Iterable[dict[str, Any]] | None = None,
) -> list[str]:
    """Context list siap dipakai prompt dan ``retrieved_contexts`` RAGAS."""
    contexts = [serialize_card(card) for card in cards if card]
    relation = format_relation_evidence(relation_evidence)
    if relation:
        contexts.append(relation)
    return contexts


def context_text(contexts: list[str]) -> str:
    return CONTEXT_SEPARATOR.join(f"- {context}" for context in contexts)


def context_hash(
    contexts: list[str],
    *,
    schema_version: str = CONTEXT_SCHEMA_VERSION,
    relation_evidence: Iterable[dict[str, Any]] | None = None,
) -> str:
    payload = {
        "schema_version": schema_version,
        "contexts": list(contexts),
        "relation_evidence": list(relation_evidence or []),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
