from __future__ import annotations

from src.retrieval import hybrid


def card(code: str, name: str, **extra):
    return {
        "cardCode": code,
        "name": name,
        "cost": 1,
        "collectible": True,
        "keywords": [],
        "regions": [],
        "subtypes": [],
        "descriptionRaw": "",
        **extra,
    }


def test_rank_graph_cards_prefers_exact_name() -> None:
    cards = [
        card("A", "Yasuo's Steel Tempest"),
        card("B", "Yasuo"),
        card("C", "Yasuo"),
    ]
    ranked = hybrid.rank_graph_cards(cards, "Yasuo")
    assert ranked[0]["cardCode"] == "B"
    assert ranked[1]["cardCode"] == "C"


def test_hybrid_search_fuses_and_dedupes(monkeypatch) -> None:
    graph_cards = [card("A", "Alpha"), card("B", "Beta")]
    vector_cards = [
        {"card_code": "B", "name": "Beta", "score": 0.9},
        {"card_code": "C", "name": "Gamma", "score": 0.8},
    ]
    monkeypatch.setattr(hybrid.queries, "search", lambda *args, **kwargs: graph_cards)
    monkeypatch.setattr(
        "src.vector.search.vector_search",
        lambda *args, **kwargs: vector_cards,
    )

    results = hybrid.hybrid_search(
        "Alpha Beta",
        top_k=3,
        driver=object(),
        expand=False,
    )

    assert [item["card_code"] for item in results] == ["B", "A", "C"]
    assert results[0]["sources"] == ["graph", "vector"]
    assert len({item["card_code"] for item in results}) == 3


def test_hybrid_search_falls_back_to_graph(monkeypatch) -> None:
    graph_cards = [card("A", "Alpha")]
    monkeypatch.setattr(hybrid.queries, "search", lambda *args, **kwargs: graph_cards)
    monkeypatch.setattr(
        "src.vector.search.vector_search",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("qdrant down")),
    )

    results = hybrid.hybrid_search(
        "Alpha",
        top_k=3,
        driver=object(),
        expand=False,
    )

    assert [item["card_code"] for item in results] == ["A"]
    assert results[0]["sources"] == ["graph"]
