"""Intent-aware routing untuk hybrid GraphRAG.

Router ini memilih jalur yang paling sesuai:
- graph attributes untuk filter struktural;
- graph REFERENCES untuk "kartu yang menyebut X";
- graph ASSOCIATED_WITH untuk level-up dan champion spell;
- vector untuk semantic effect dan cross-lingual;
- hybrid untuk campuran struktur dan semantic.
"""

from __future__ import annotations

import logging
from typing import Any

from src.graph import queries
from src.retrieval.hybrid import hybrid_search, rank_graph_cards
from src.retrieval.intent import classify_intent

logger = logging.getLogger(__name__)


def _graph_items(
    cards: list[dict[str, Any]],
    route: str,
    top_k: int,
    *,
    anchors: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Bungkus kartu graph menjadi item retrieval.

    ``anchors`` berisi kartu sumber yang bukan jawaban tetapi wajib ada di
    konteks (mis. champion dasar untuk query level-up). Anchor disimpan di
    field ``related`` agar tidak mengubah ranking jawaban.
    """
    ranked = rank_graph_cards(cards, "")
    items: list[dict[str, Any]] = []
    for card in ranked[:top_k]:
        code = card.get("cardCode")
        if not code:
            continue
        payload = dict(card)
        payload["card_code"] = code
        payload["cardCode"] = code
        payload["_route"] = route
        payload["sources"] = ["graph"]
        if anchors:
            payload["related"] = [
                {
                    "card_code": anchor.get("cardCode"),
                    "name": anchor.get("name"),
                    "relTypes": [route],
                    "depth": 0,
                }
                for anchor in anchors
                if anchor.get("cardCode")
            ]
        items.append(payload)
    return items


def _fallback_vector(
    query: str,
    filters: dict[str, Any] | None,
    top_k: int,
    *,
    vector_client: Any | None,
    model: Any | None,
) -> list[dict[str, Any]]:
    try:
        from src.vector.search import vector_search

        rows = vector_search(
            query,
            filters=filters or None,
            top_k=top_k,
            client=vector_client,
            model=model,
        )
        for row in rows:
            row["_route"] = "vector_fallback"
            code = row.get("card_code") or row.get("cardCode")
            if code:
                row["card_code"] = code
                row["cardCode"] = code
        return rows
    except Exception as exc:  # noqa: BLE001 - fallback terakhir
        logger.warning("Vector fallback gagal: %s", exc)
        return []


def _attach_related(
    driver: Any | None,
    items: list[dict[str, Any]],
    *,
    limit: int = 3,
) -> None:
    """Lampirkan kartu terkait satu hop sebagai bukti pendukung."""
    if driver is None:
        return
    for item in items:
        code = item.get("card_code") or item.get("cardCode")
        if not code:
            continue
        try:
            related = queries.related(
                driver,
                code,
                rel_types=["ASSOCIATED_WITH", "REFERENCES"],
                depth=1,
                limit=limit,
            )
        except Exception as exc:  # noqa: BLE001 - bukti tambahan opsional
            logger.debug("Expansion gagal untuk %s: %s", code, exc)
            continue
        item["related"] = [
            {
                "card_code": (entry.get("card") or {}).get("cardCode"),
                "name": (entry.get("card") or {}).get("name"),
                "relTypes": entry.get("relTypes"),
                "depth": entry.get("depth"),
            }
            for entry in related
            if (entry.get("card") or {}).get("cardCode")
        ]


def intent_aware_search(
    query: str,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    *,
    driver: Any | None = None,
    vector_client: Any | None = None,
    model: Any | None = None,
) -> list[dict[str, Any]]:
    """Pilih retriever berdasarkan intent query."""
    decision = classify_intent(query, filters)
    intent = decision["intent"]
    effective_filters = decision.get("filters") or {}

    if intent == "out_of_scope":
        return []

    if driver is not None:
        if intent in {"references", "level_up", "champion_spell"} and decision.get(
            "target_code"
        ):
            anchors: list[dict[str, Any]] = []
            try:
                detail = queries.detail(driver, decision["target_code"])
                if detail.get("card"):
                    anchors = [detail["card"]]
            except Exception as exc:  # noqa: BLE001 - anchor bersifat opsional
                logger.debug("Gagal ambil anchor %s: %s", decision["target_code"], exc)

            if intent == "references":
                rows = queries.mentions_of(driver, decision["target_code"])
                cards = [row.get("card") or {} for row in rows]
                items = _graph_items(
                    cards, "graph_references", top_k, anchors=anchors
                )
                if items:
                    return items

            if intent == "level_up":
                cards = queries.level_up(driver, decision["target_code"])
                items = _graph_items(
                    cards, "graph_level_up", top_k, anchors=anchors
                )
                if items:
                    return items

            if intent == "champion_spell":
                cards = queries.champion_spell(driver, decision["target_code"])
                items = _graph_items(
                    cards, "graph_champion_spell", top_k, anchors=anchors
                )
                if items:
                    return items

        if intent == "structured":
            graph_filters = effective_filters or {"text": query}
            cards = queries.search(
                driver,
                graph_filters,
                limit=max(top_k * 5, 30),
            )
            items = _graph_items(cards, "graph_attributes", top_k)
            if items:
                return items

    if intent == "mixed":
        # Filter struktural dipakai sebagai batasan, bukan sebagai sumber
        # kandidat: graph filter bisa mengembalikan ratusan kartu yang lolos
        # filter tapi tidak relevan secara semantik. Vector yang menyaring
        # relevansi, graph hanya memperluas bukti setelahnya.
        items = _fallback_vector(
            query,
            effective_filters or None,
            top_k,
            vector_client=vector_client,
            model=model,
        )
        if items:
            _attach_related(driver, items, limit=3)
            return items
        return hybrid_search(
            query,
            top_k=top_k,
            filters=effective_filters or None,
            driver=driver,
            vector_client=vector_client,
            model=model,
            expand=True,
        )

    if intent in {"semantic", "references", "level_up", "champion_spell"}:
        items = _fallback_vector(
            query,
            effective_filters or None,
            top_k,
            vector_client=vector_client,
            model=model,
        )
        if items:
            return items

    # Fallback terakhir: hybrid bila graph tidak menghasilkan apa pun.
    return hybrid_search(
        query,
        top_k=top_k,
        filters=effective_filters or None,
        driver=driver,
        vector_client=vector_client,
        model=model,
        expand=True,
    )
