from __future__ import annotations

from typing import Any

from src.retrieval import hybrid


def test_hybrid_normalizes_graph_and_fuses(monkeypatch) -> None:
    graph_filters: dict[str, Any] = {}

    def fake_graph_search(driver, filters, limit):
        graph_filters.update(filters)
        return [{"cardCode": "A", "name": "Alpha"}, {"cardCode": "B", "name": "Beta"}]

    monkeypatch.setattr(hybrid.queries, "search", fake_graph_search)
    monkeypatch.setattr(
        hybrid,
        "vector_search",
        lambda query, filters, top_k, **kwargs: [
            {"card_code": "B", "score": 0.9},
            {"card_code": "C", "score": 0.8},
        ],
    )

    results = hybrid.hybrid_search("Yasuo", top_k=3, driver=object())

    # B muncul di graph & vector; A hanya graph; C hanya vector.
    assert [item["card_code"] for item in results] == ["B", "A", "C"]
    assert results[0]["fusion_score"] > results[1]["fusion_score"] > results[2]["fusion_score"]
    assert graph_filters == {"text": "Yasuo"}


def test_hybrid_passes_filters_to_both(monkeypatch) -> None:
    seen: dict[str, Any] = {}

    def fake_graph_search(driver, filters, limit):
        seen["graph"] = filters
        return []

    def fake_vector_search(query, filters, top_k, **kwargs):
        seen["vector"] = filters
        return [{"card_code": "A"}]

    monkeypatch.setattr(hybrid.queries, "search", fake_graph_search)
    monkeypatch.setattr(hybrid, "vector_search", fake_vector_search)

    filters = {"region": "Ionia", "keyword": "Elusive"}
    hybrid.hybrid_search("kartu elusive", filters, top_k=5, driver=object())

    assert seen["graph"] == filters
    assert seen["vector"] == filters


def test_hybrid_skips_retrieval_on_empty_query(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("retriever tidak boleh dipanggil")

    monkeypatch.setattr(hybrid.queries, "search", fail)
    monkeypatch.setattr(hybrid, "vector_search", fail)

    assert hybrid.hybrid_search("   ", driver=object()) == []


def test_hybrid_output_is_normalized(monkeypatch) -> None:
    monkeypatch.setattr(
        hybrid.queries,
        "search",
        lambda *args, **kwargs: [
            {
                "cardCode": "A",
                "name": "Alpha",
                "setRef": "Set1",
                "hasNativeText": True,
                "textStatus": "native",
                "assetFull": "http://example/A-full.png",
            }
        ],
    )
    monkeypatch.setattr(hybrid, "vector_search", lambda *args, **kwargs: [])

    [card] = hybrid.hybrid_search("Yasuo", driver=object())

    assert card["card_code"] == "A"
    assert card["set"] == "Set1"
    assert card["has_native_text"] is True
    assert card["text_status"] == "native"
    assert "assetFull" not in card and "cardCode" not in card


def test_hybrid_uses_graph_only_for_unsupported_filters(monkeypatch) -> None:
    monkeypatch.setattr(
        hybrid.queries,
        "search",
        lambda *args, **kwargs: [{"cardCode": "A", "name": "Alpha"}],
    )

    def fail(*args, **kwargs):
        raise AssertionError("vector tidak boleh dipanggil")

    monkeypatch.setattr(hybrid, "vector_search", fail)

    results = hybrid.hybrid_search(
        "kartu yang bisa memblok fearsome",
        {"type": "Unit", "min_attack": 3, "exclude_keywords": ["Immobile"]},
        driver=object(),
    )
    assert [item["card_code"] for item in results] == ["A"]
