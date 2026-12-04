"""Hybrid retrieval: graph (Neo4j) + vector (Qdrant) digabung dengan RRF."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from src.graph import queries
from src.vector.search import vector_search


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


_CARD_FIELDS: dict[str, tuple[str, ...]] = {
    "card_code": ("card_code", "cardCode"),
    "name": ("name",),
    "type": ("type",),
    "supertype": ("supertype",),
    "regions": ("regions",),
    "keywords": ("keywords",),
    "subtypes": ("subtypes",),
    "formats": ("formats",),
    "cost": ("cost",),
    "attack": ("attack",),
    "health": ("health",),
    "rarity": ("rarity",),
    "set": ("set", "setRef"),
    "collectible": ("collectible",),
    "has_native_text": ("has_native_text", "hasNativeText"),
    "text_status": ("text_status", "textStatus"),
}


def _normalize_card(item: dict[str, Any]) -> dict[str, Any]:
    """Samakan payload graph (camelCase) dan vector (snake_case) ke satu bentuk."""
    card = {
        field: item[key]
        for field, keys in _CARD_FIELDS.items()
        for key in keys
        if item.get(key) not in (None, "")
    }
    for key in ("score", "fusion_score"):
        if key in item:
            card[key] = item[key]
    return card


_GRAPH_ONLY_FILTERS = {"is_base_champion", "exclude_keywords", "text", "spell_speed"}


def hybrid_search(
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int = 10,
    *,
    driver: Any | None = None,
    client: Any | None = None,
    model: Any | None = None,
    use_vector: bool = True,
) -> list[dict[str, Any]]:
    """Cari kartu dengan graph + vector, lalu gabung memakai RRF.

    Tanpa filter terstruktur, query dipakai sebagai ``text`` untuk graph
    sehingga pencarian nama kartu tetap kena. ``driver=None`` melewati graph
    (dipakai tes dan mode vector-only).

    Filter yang tidak didukung payload vector (mis. ``is_base_champion``,
    ``exclude_keywords``) membuat hasil vector bisa melanggar filter, jadi
    pencarian jatuh ke graph-only agar hasil tetap benar.
    """
    if not query.strip():
        return []

    active_filters = filters or {}
    if _GRAPH_ONLY_FILTERS & set(active_filters):
        use_vector = False

    result_lists: list[list[dict[str, Any]]] = []

    if driver is not None:
        # shortcut: graph belum punya skor relevansi (masih ORDER BY cost, name);
        # ganti dengan ranked candidate list saat graph scoring tersedia.
        graph_filters = active_filters or {"text": query}
        result_lists.append(
            [
                _normalize_card(item)
                for item in queries.search(driver, graph_filters, limit=top_k)
            ]
        )

    if use_vector:
        result_lists.append(
            [
                _normalize_card(item)
                for item in vector_search(query, filters, top_k, client=client, model=model)
            ]
        )

    return reciprocal_rank_fusion(result_lists, key="card_code")[:top_k]
