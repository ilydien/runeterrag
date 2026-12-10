from __future__ import annotations

from benchmarks.v04 import generate_answers as gen
from src.api.llm import GenerationAttempt, GenerationResult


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
        "generate_answer_result",
        lambda query, cards, **kwargs: GenerationResult(
            answer="Chakram Dancer (01IO001) menarik kartu.",
            attempts=[
                GenerationAttempt(
                    attempt=1,
                    messages=[{"role": "user", "content": "prompt"}],
                    status="success",
                )
            ],
        ),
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
    assert record["response_status"] == "normal"
    assert record["retrieved_card_codes"] == ["01IO001", "01IO002"]
    assert record["generation_card_codes"] == ["01IO001", "01IO002"]
    assert record["generation_contexts"] == record["contexts"]
    assert record["context_count"] == 2
    assert record["context_hash"]
    assert record["generation_messages"][0]["status"] == "success"
    assert len(record["contexts"]) == 2
    assert "draw 1" in record["contexts"][0]


def test_generate_one_falls_back_when_api_returns_none(monkeypatch):
    cards = {"01IO001": card("01IO001", "Chakram Dancer", "Text.")}
    monkeypatch.setattr(
        gen.llm,
        "generate_answer_result",
        lambda *args, **kwargs: GenerationResult(answer=None, error="error"),
    )

    record = gen.generate_one(
        query(),
        retriever=FakeRetriever(),
        cards_by_code=cards,
    )

    assert record["llm_used"] is False
    assert record["response_status"] == "fallback"
    assert "Kandidat hasil retrieval" in record["answer"]
    assert "Chakram Dancer (01IO001)" in record["answer"]


def test_context_text_contains_description():
    text = gen.context_text(card("01IO001", "Chakram Dancer", "When I attack, draw 1."))
    assert "Chakram Dancer (01IO001)" in text
    assert "text=When I attack, draw 1." in text


def test_drop_ids_only_removes_selected_records(tmp_path):
    path = tmp_path / "generation.jsonl"
    path.write_text('{"query_id":"A"}\n{"query_id":"B"}\n', encoding="utf-8")
    gen.drop_ids(path, {"A"})
    assert path.read_text().strip() == '{"query_id": "B"}'
