"""Penanda varian kartu dari struktur graph.

Kartu level 2 sering memakai nama tampilan yang sama dengan kartu dasarnya,
misalnya ``Garen (01DE012)`` dan ``Garen (01DE012T1)``. Tanpa penanda, model
generator tidak bisa membedakan keduanya karena yang terlihat hanya nama.

Modul ini menurunkan penanda dari edge ``ASSOCIATED_WITH`` dan hanya memakai
edge yang kedua ujungnya ada di konteks. Artinya sistem nyata bisa
menghasilkannya tanpa mengetahui jawaban benchmark.
"""

from __future__ import annotations

from typing import Any

_ROLE_TO_LABEL = {
    "LEVELS_INTO": "level 2 dari {name}",
    "CHAMPION_SPELL": "spell champion dari {name}",
}


def annotate_cards(
    cards: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Tambahkan field ``variant`` pada kartu yang punya relasi di konteks."""
    present = {
        str(card.get("cardCode")) for card in cards if card.get("cardCode")
    }
    names = {
        str(card.get("cardCode")): str(card.get("name") or "")
        for card in cards
        if card.get("cardCode")
    }
    labels: dict[str, str] = {}
    for edge in edges:
        src = str(edge.get("srcKey"))
        dst = str(edge.get("dstKey"))
        if src not in present or dst not in present:
            continue
        role = (edge.get("props") or {}).get("role")
        template = _ROLE_TO_LABEL.get(str(role))
        if template:
            labels[dst] = template.format(name=names.get(src, src))

    annotated: list[dict[str, Any]] = []
    for card in cards:
        payload = dict(card)
        label = labels.get(str(payload.get("cardCode")))
        if label:
            payload["variant"] = label
        annotated.append(payload)
    return annotated
