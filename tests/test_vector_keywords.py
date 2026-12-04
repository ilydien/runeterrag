from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.vector.load import build_keyword_records
from src.vector.schema import keyword_point_id, point_id
from src.vector.search import keyword_search


class FakeModel:
    def encode(self, texts, **kwargs):
        assert texts and texts[0].startswith("query: ")
        return [[0.1, 0.2, 0.3]]


@dataclass
class FakePoint:
    score: float
    payload: dict[str, Any]


class FakeResponse:
    def __init__(self, points):
        self.points = points


class FakeClient:
    def __init__(self, points):
        self.points = points
        self.kwargs = None

    def query_points(self, **kwargs):
        self.kwargs = kwargs
        return FakeResponse(self.points)


def test_build_keyword_records() -> None:
    keywords = [
        {"label": "Keyword", "name": "Elusive", "props": {"description": "Can only be blocked by an Elusive unit."}},
        {"label": "Keyword", "name": "Fearsome", "props": {"description": "Can only be blocked by enemies with 3 or more Power."}},
    ]
    records = build_keyword_records(keywords, embedding_model="dummy")

    assert records[0]["id"] == keyword_point_id("Elusive")
    assert records[0]["id"] != point_id("Elusive")
    assert records[0]["payload"]["kind"] == "keyword"
    assert records[0]["payload"]["name"] == "Elusive"
    assert "Can only be blocked" in records[0]["text"]
    assert "Keyword: Fearsome" in records[1]["text"]


def test_keyword_search_filters_kind_and_dedupes() -> None:
    client = FakeClient(
        [
            FakePoint(0.91, {"kind": "keyword", "name": "Elusive", "description": "Can only be blocked by an Elusive unit."}),
            FakePoint(0.88, {"kind": "keyword", "name": "Sharpsight", "description": "Can block Elusive units"}),
            FakePoint(0.80, {"kind": "keyword", "name": "Elusive", "description": "duplicate"}),
        ]
    )

    results = keyword_search("apa yang bisa memblok elusive", top_k=3, client=client, model=FakeModel())

    assert [item["name"] for item in results] == ["Elusive", "Sharpsight"]
    assert results[0]["score"] == 0.91
    assert client.kwargs["limit"] == 3
    assert client.kwargs["query_filter"].must[0].key == "kind"


def test_keyword_search_empty_query() -> None:
    client = FakeClient([])
    assert keyword_search("   ", client=client, model=FakeModel()) == []
