"""Hybrid retrieval graph + vector + Reciprocal Rank Fusion.

Graph memberi kandidat yang presisi secara struktural, vector memberi kandidat
yang mirip secara semantik. Keduanya digabung berdasarkan peringkat, bukan
skor mentah, lalu kandidat teratas dapat diperluas satu hop melalui graph.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Iterable

from src.common.text import normalize_name
from src.graph import queries
from src.retrieval.intent import parse_query_filters

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    result_lists: Iterable[list[dict[str, Any]]],
    key: str = "card_code",
    k: int = 60,
) -> list[dict[str, Any]]:
    """Gabungkan beberapa daftar hasil dengan Reciprocal Rank Fusion.

    Parameters
    ----------
    result_lists:
        Daftar hasil retriever; setiap item minimal punya field ``key``.
    key:
        Field identitas kartu (default ``card_code``).
    k:
        Konstanta RRF (umumnya 60).
    """
    scores: dict[str, float] = defaultdict(float)
    payload: dict[str, dict[str, Any]] = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            identifier = item.get(key)
            if not identifier:
                continue
            scores[identifier] += 1.0 / (k + rank)
            payload.setdefault(identifier, item)

    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [
        {**payload[identifier], "fusion_score": score}
        for identifier, score in ranked
    ]


def _card_code(card: dict[str, Any]) -> str:
    return str(card.get("cardCode") or card.get("card_code") or "")


def _query_tokens(query: str) -> list[str]:
    normalized = normalize_name(query)
    return [token for token in normalized.split() if len(token) > 1]


def graph_text_relevance(card: dict[str, Any], query: str) -> float:
    """Skor kecocokan teks query dengan field kartu, tanpa bonus collectible."""
    normalized_query = normalize_name(query)
    tokens = _query_tokens(query)
    name = normalize_name(str(card.get("name") or ""))
    description = normalize_name(
        " ".join(
            str(card.get(key) or "")
            for key in ("descriptionRaw", "levelupDescriptionRaw", "flavorText")
        )
    )
    keywords = [normalize_name(str(value)) for value in card.get("keywords") or []]
    regions = [normalize_name(str(value)) for value in card.get("regions") or []]
    subtypes = [normalize_name(str(value)) for value in card.get("subtypes") or []]

    value = 0.0
    if normalized_query:
        if name == normalized_query:
            value += 120.0
        elif normalized_query in name:
            value += 50.0
        for token in tokens:
            if token in name:
                value += 18.0
            if token in keywords:
                value += 14.0
            if token in regions:
                value += 10.0
            if token in subtypes:
                value += 6.0
            if token in description:
                value += 3.0
    return value


def graph_relevance(card: dict[str, Any], query: str) -> float:
    """Skor ranking graph, termasuk tie-break collectible."""
    value = graph_text_relevance(card, query)
    if bool(card.get("collectible")):
        value += 1.0
    return value


def rank_graph_cards(
    cards: list[dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    """Beri ranking relevansi sederhana pada hasil graph.

    Filter graph adalah syarat kelayakan. Ranking ini menentukan urutan di
    antara kandidat yang sudah lolos filter, sehingga kontribusi graph dalam
    RRF tidak lagi sekadar ``ORDER BY cost, name``.
    """
    return sorted(
        cards,
        key=lambda card: (
            -graph_relevance(card, query),
            int(card.get("cost") or 0),
            normalize_name(str(card.get("name") or "")),
        ),
    )


def _graph_items(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for card in cards:
        code = _card_code(card)
        if not code:
            continue
        payload = dict(card)
        payload["card_code"] = code
        payload["cardCode"] = code
        payload["_source"] = "graph"
        items.append(payload)
    return items


def _vector_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in items:
        code = _card_code(item)
        if not code:
            continue
        payload = dict(item)
        payload["card_code"] = code
        payload["cardCode"] = code
        payload["_source"] = "vector"
        normalized.append(payload)
    return normalized


def _merge_payloads(
    graph_by_code: dict[str, dict[str, Any]],
    vector_by_code: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for code in set(graph_by_code) | set(vector_by_code):
        payload = dict(vector_by_code.get(code, {}))
        payload.update(graph_by_code.get(code, {}))
        payload["card_code"] = code
        payload["cardCode"] = code
        payload["sources"] = [
            source
            for source, present in (
                ("graph", code in graph_by_code),
                ("vector", code in vector_by_code),
            )
            if present
        ]
        merged[code] = payload
    return merged


def _expand_related(
    driver: Any,
    items: list[dict[str, Any]],
    *,
    limit: int = 3,
) -> None:
    if driver is None:
        return
    for item in items:
        code = _card_code(item)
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
        except Exception as exc:  # noqa: BLE001 - expansion bersifat opsional
            logger.debug("Graph expansion gagal untuk %s: %s", code, exc)
            continue
        item["related"] = [
            {
                "card_code": _card_code(entry.get("card") or {}),
                "name": (entry.get("card") or {}).get("name"),
                "relTypes": entry.get("relTypes"),
                "depth": entry.get("depth"),
            }
            for entry in related
            if _card_code(entry.get("card") or {})
        ]


def hybrid_search(
    query: str,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    *,
    driver: Any | None = None,
    vector_client: Any | None = None,
    model: Any | None = None,
    expand: bool = True,
    graph_provider: Any | None = None,
) -> list[dict[str, Any]]:
    """Cari kartu dengan graph + vector, lalu gabungkan memakai RRF.

    Graph search tetap menjadi sumber kandidat struktural. Vector search
    bersifat opsional: jika Qdrant atau model belum siap, graph-only tetap
    dapat dipakai agar API tidak mati total.

    ``graph_provider`` opsional adalah provider kandidat graph (gold/regex/llm).
    Jika diberikan, provider yang menentukan filter/Cypher graph; filter hasil
    provider juga dipakai untuk pre-filter vector.
    """
    explicit_filters = dict(filters or {})
    graph_result = None
    graph_cards: list[dict[str, Any]] = []
    vector_cards: list[dict[str, Any]] = []

    if graph_provider is not None:
        filters = explicit_filters
        if driver is not None:
            try:
                graph_result = graph_provider.search(
                    driver,
                    query,
                    explicit_filters,
                    limit=max(top_k * 5, 30),
                )
                graph_cards = graph_result.cards
                filters = {**explicit_filters, **(graph_result.filters or {})}
            except Exception as exc:  # noqa: BLE001
                logger.warning("Graph provider gagal: %s", exc)
    else:
        filters = {**parse_query_filters(query), **explicit_filters}
        if driver is not None:
            try:
                graph_filters = dict(filters) if filters else {"text": query}
                graph_cards = queries.search(
                    driver,
                    graph_filters,
                    limit=max(top_k * 5, 30),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Graph search gagal: %s", exc)

    try:
        from src.vector.search import vector_search

        vector_cards = vector_search(
            query,
            filters=filters,
            top_k=max(top_k * 3, 20),
            client=vector_client,
            model=model,
        )
    except Exception as exc:  # noqa: BLE001 - fallback ke graph-only
        logger.warning("Vector search tidak tersedia: %s", exc)

    preserve_order = bool(getattr(graph_result, "preserve_order", False))
    graph_ranked_cards = (
        graph_cards if preserve_order else rank_graph_cards(graph_cards, query)
    )
    if not filters and not preserve_order:
        # Tanpa filter struktural, hasil graph yang tidak punya kaitan dengan
        # query hanya akan menjadi noise di RRF. Vector yang menangani query
        # semantik seperti sinonim atau bahasa Indonesia.
        graph_ranked_cards = [
            card
            for card in graph_ranked_cards
            if graph_text_relevance(card, query) > 0
        ]
    graph_ranked = _graph_items(graph_ranked_cards)
    vector_ranked = _vector_items(vector_cards)

    if not graph_ranked and not vector_ranked:
        return []

    fused = reciprocal_rank_fusion(
        [graph_ranked, vector_ranked],
        key="card_code",
        k=60,
    )
    graph_by_code = {item["card_code"]: item for item in graph_ranked}
    vector_by_code = {item["card_code"]: item for item in vector_ranked}
    merged = _merge_payloads(graph_by_code, vector_by_code)

    results: list[dict[str, Any]] = []
    for item in fused:
        code = item["card_code"]
        payload = {**merged.get(code, {}), **item}
        payload["card_code"] = code
        payload["cardCode"] = code
        results.append(payload)
        if len(results) >= max(1, int(top_k)):
            break

    if expand:
        _expand_related(driver, results)
    return results
