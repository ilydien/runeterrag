"""Mode retrieval untuk demo UI.

Mode di sini adalah baseline eksperimen, bukan intent-aware. Pemilihan mode
dilakukan oleh pengguna lewat UI, sehingga perilaku retrieval transparan.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.graph import queries
from src.retrieval.graph_provider import get_default_provider
from src.retrieval.hybrid import hybrid_search, rank_graph_cards

MODES = (
    "vector",
    "graph",
    "hybrid",
    "hybrid_expand",
    "semantic_first",
    "hybrid_weighted",
)

MODE_LABELS = {
    "vector": "Vector",
    "graph": "Graph",
    "hybrid": "Hybrid",
    "hybrid_expand": "Hybrid + Expansion",
    "semantic_first": "Semantic First",
    "hybrid_weighted": "Hybrid Weighted",
}


def _pack(cards: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for card in cards:
        code = card.get("cardCode") or card.get("card_code")
        if not code:
            continue
        payload = dict(card)
        payload["cardCode"] = code
        payload["card_code"] = code
        payload["_route"] = source
        payload["sources"] = [source]
        items.append(payload)
    return items


def _graph_cards(
    query: str,
    filters: dict[str, Any],
    *,
    driver: Any,
    top_k: int,
    provider: Any | None = None,
) -> list[dict[str, Any]]:
    if provider is not None:
        result = provider.search(
            driver,
            query,
            filters,
            limit=max(top_k * 5, 30),
        )
        return result.cards[:top_k]
    graph_filters = dict(filters) if filters else {"text": query}
    cards = queries.search(driver, graph_filters, limit=max(top_k * 5, 30))
    return rank_graph_cards(cards, query)[:top_k]


def _vector_cards(
    query: str,
    filters: dict[str, Any],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    from src.vector.search import vector_search

    return vector_search(query, filters=filters or None, top_k=max(top_k * 3, 20))


def _weighted(
    query: str,
    filters: dict[str, Any],
    *,
    driver: Any,
    top_k: int,
    graph_weight: float = 0.5,
    provider: Any | None = None,
) -> list[dict[str, Any]]:
    graph = _graph_cards(
        query,
        filters,
        driver=driver,
        top_k=max(top_k * 2, 20),
        provider=provider,
    )
    vector_filters = dict(filters)
    if provider is not None and provider.last_result is not None:
        vector_filters = {
            **vector_filters,
            **(provider.last_result.filters or {}),
        }
    vector = _vector_cards(
        query,
        vector_filters,
        top_k=max(top_k * 2, 20),
    )
    scores: dict[str, float] = defaultdict(float)
    payload: dict[str, dict[str, Any]] = {}
    for ranked, weight in ((graph, graph_weight), (vector, 1.0)):
        for rank, card in enumerate(ranked, start=1):
            code = str(card.get("cardCode") or card.get("card_code"))
            if not code:
                continue
            scores[code] += weight / (60 + rank)
            payload.setdefault(code, card)
    ordered = sorted(scores, key=lambda code: scores[code], reverse=True)[:top_k]
    return _pack([payload[code] for code in ordered], "hybrid_weighted")


def retrieve(
    query: str,
    mode: str,
    *,
    filters: dict[str, Any] | None = None,
    driver: Any,
    top_k: int = 10,
    graph_provider: Any | None = None,
) -> list[dict[str, Any]]:
    filters = filters or {}
    provider = graph_provider
    if provider is None and mode in {
        "graph",
        "hybrid",
        "hybrid_expand",
        "hybrid_weighted",
    }:
        provider = get_default_provider()
    if mode == "vector":
        return _pack(_vector_cards(query, filters, top_k=top_k)[:top_k], "vector")
    if mode == "graph":
        return _pack(
            _graph_cards(
                query,
                filters,
                driver=driver,
                top_k=top_k,
                provider=provider,
            ),
            "graph",
        )
    if mode == "hybrid":
        return hybrid_search(
            query,
            top_k=top_k,
            filters=filters,
            driver=driver,
            expand=False,
            graph_provider=provider,
        )
    if mode == "hybrid_expand":
        return hybrid_search(
            query,
            top_k=top_k,
            filters=filters,
            driver=driver,
            expand=True,
            graph_provider=provider,
        )
    if mode == "semantic_first":
        seeds = _vector_cards(query, filters, top_k=max(top_k * 2, 20))
        ordered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for seed in seeds:
            code = str(seed.get("cardCode") or seed.get("card_code") or "")
            if code and code not in seen:
                seen.add(code)
                ordered.append(seed)
            try:
                related = queries.related(
                    driver,
                    code,
                    rel_types=["ASSOCIATED_WITH", "REFERENCES"],
                    depth=1,
                    limit=3,
                )
            except Exception:
                related = []
            for entry in related:
                card = entry.get("card") or {}
                related_code = str(card.get("cardCode") or "")
                if related_code and related_code not in seen:
                    seen.add(related_code)
                    ordered.append(card)
                if len(ordered) >= top_k:
                    return _pack(ordered[:top_k], "semantic_first")
            if len(ordered) >= top_k:
                break
        return _pack(ordered[:top_k], "semantic_first")
    if mode == "hybrid_weighted":
        return _weighted(
            query,
            filters,
            driver=driver,
            top_k=top_k,
            provider=provider,
        )
    raise ValueError(f"mode retrieval tidak dikenal: {mode}")
