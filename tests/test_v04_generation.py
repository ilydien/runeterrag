from __future__ import annotations

from benchmarks.v04 import generate_answers as gen


def card(code: str, name: str, text: str) -> dict:
    return {
        "cardCode": code,
        "name": name,
        "type": "Unit",
        "regions": ["Ionia"],
        "cost": 2,
        "attack": 2,
        "health": 2,
        "keywords": ["Quick Attack"],
        "descriptionRaw": text,
    }


def query() -> dict:
    return {
        "query_id": "EL01",
        "query": "Cari kartu Chakram Dancer.",
        "category": "entity_lookup",
        "split": "evaluation",
    }


class FakeRetriever:
    def run(self, query):
        return (
            {"vector": ["01IO001"], "graph": ["01IO002"], "hybrid": ["01IO001", "01IO002"]},
            {"vector": 1.0, "graph": 2.0, "hybrid": 3.0},
            {"cypher_attempts": 1},
        )


def test_generate_one_builds_ragas_ready_record(monkeypatch):
    cards = {
        "01IO001": card("01IO001", "Chakram Dancer", "When I attack, draw 1."),
        "01IO002": card("01IO002", "Other", "A different effect."),
    }
    monkeypatch.setattr(
        gen.llm,
        "generate_answer",
        lambda query, cards, **kwargs: "Chakram Dancer (01IO001) menarik kartu.",
    )

    record = gen.generate_one(
        query(),
        retriever=FakeRetriever(),
        cards_by_code=cards,
    )

    assert record["query_id"] == "EL01"
    assert record["answer"].startswith("Chakram Dancer")
    assert record["citations"] == ["01IO001"]
    assert record["card_codes"] == ["01IO001", "01IO002"]
    assert record["llm_used"] is True
    assert len(record["contexts"]) == 2
    assert "draw 1" in record["contexts"][0]


def test_generate_one_falls_back_when_api_returns_none(monkeypatch):
    cards = {"01IO001": card("01IO001", "Chakram Dancer", "Text.")}
    monkeypatch.setattr(gen.llm, "generate_answer", lambda *args, **kwargs: None)

    record = gen.generate_one(
        query(),
        retriever=FakeRetriever(),
        cards_by_code=cards,
    )

    assert record["llm_used"] is False
    assert "Chakram Dancer (01IO001)" in record["answer"]


def test_context_text_contains_description():
    text = gen.context_text(card("01IO001", "Chakram Dancer", "When I attack, draw 1."))
    assert "Chakram Dancer (01IO001)" in text
    assert "text=When I attack, draw 1." in text
