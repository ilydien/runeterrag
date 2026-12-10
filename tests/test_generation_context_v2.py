from __future__ import annotations

from benchmarks.v04 import generate_answers as gen
from src.api.llm import GenerationAttempt, GenerationResult
from src.generation.context import (
    CONTEXT_SCHEMA_VERSION,
    context_hash,
    serialize_card,
    serialize_contexts,
)
from src.generation.prompt import build_context


def card(code: str, name: str, **extra):
    value = {
        "cardCode": code,
        "name": name,
        "type": "Unit",
        "regions": ["Shadow Isles"],
        "rarity": "COMMON",
        "set": "Set1",
        "setDisplayName": "Foundations",
        "cost": 1,
        "attack": 0,
        "health": 0,
        "keywords": ["Burst"],
        "subtypes": [],
        "descriptionRaw": "Text.",
        "levelupDescriptionRaw": "",
    }
    value.update(extra)
    return value


def test_context_serializer_keeps_rarity_set_and_zero_stats():
    text = serialize_card(card("01SI001", "Test"))
    assert "rarity=COMMON" in text
    assert "set=Set1" in text
    assert "set_name=Foundations" in text
    assert "stats=0/0" in text


def test_context_serializer_does_not_truncate():
    text = serialize_card(card("01SI001", "Test", descriptionRaw="x" * 5000))
    assert "x" * 5000 in text


def test_context_serializer_keeps_all_ten_cards():
    cards = [card(f"01SI{i:03d}", f"Card {i}") for i in range(10)]
    contexts = serialize_contexts(cards)
    assert len(contexts) == 10
    rendered = build_context(cards)
    assert rendered.count("\n- ") == 9
    assert all(f"Card {i}" in rendered for i in range(10))


def test_context_hash_is_deterministic_and_changes_on_input():
    contexts = ["Card A (01SI001)"]
    first = context_hash(contexts)
    assert first == context_hash(contexts)
    assert first != context_hash(["Card B (01SI002)"])
    assert CONTEXT_SCHEMA_VERSION == "context-v2"


def test_relation_evidence_is_serialized_not_ranked():
    evidence = [
        {
            "source": {"cardCode": "01IO015", "name": "Yasuo"},
            "target": {"cardCode": "01IO015T1", "name": "Yasuo"},
            "type": "ASSOCIATED_WITH",
            "role": "LEVELS_INTO",
            "properties": {"role": "LEVELS_INTO"},
            "path": ["01IO015", "01IO015T1"],
        }
    ]
    contexts = serialize_contexts([card("01IO015", "Yasuo")], evidence)
    assert "ranks" not in contexts[-1].lower()
    assert "ASSOCIATED_WITH [role=LEVELS_INTO]" in contexts[-1]


class FakeRetriever:
    def run(self, query):
        return (
            {
                "vector": [f"01SI{i:03d}" for i in range(10)],
                "graph": [],
                "hybrid": [f"01SI{i:03d}" for i in range(10)],
            },
            {"vector": 1.0, "graph": 2.0, "hybrid": 3.0},
            {"cypher_attempts": 1},
        )


def test_generate_one_passes_all_ten_cards(monkeypatch):
    cards = {f"01SI{i:03d}": card(f"01SI{i:03d}", f"Card {i}") for i in range(10)}
    seen = {}

    def fake_result(query, cards, **kwargs):
        seen["count"] = len(cards)
        return GenerationResult(
            answer="Card 0 (01SI000).",
            attempts=[
                GenerationAttempt(
                    attempt=1,
                    messages=[{"role": "user", "content": "prompt"}],
                    status="success",
                )
            ],
        )

    monkeypatch.setattr(gen.llm, "generate_answer_result", fake_result)
    record = gen.generate_one(
        {
            "query_id": "Q1",
            "query": "Q?",
            "category": "structured_filter",
            "split": "evaluation",
        },
        retriever=FakeRetriever(),
        cards_by_code=cards,
    )
    assert seen["count"] == 10
    assert record["context_count"] == 10
    assert len(record["generation_card_codes"]) == 10
    assert len(record["generation_contexts"]) == 10
    assert record["retrieved_card_codes"] == record["generation_card_codes"]
    assert record["response_status"] == "normal"


def test_generate_one_fallback_is_explicitly_unverified(monkeypatch):
    cards = {"01SI000": card("01SI000", "Card 0")}
    monkeypatch.setattr(
        gen.llm,
        "generate_answer_result",
        lambda *args, **kwargs: GenerationResult(answer=None, error="offline"),
    )
    record = gen.generate_one(
        {"query_id": "Q1", "query": "Q?", "category": "entity_lookup", "split": "evaluation"},
        retriever=FakeRetriever(),
        cards_by_code=cards,
    )
    assert record["response_status"] == "fallback"
    assert "belum diverifikasi generator" in record["answer"]
    assert record["llm_used"] is False


def test_generate_one_refusal_status_comes_from_non_fallback_answer(monkeypatch):
    cards = {"01SI000": card("01SI000", "Card 0")}
    monkeypatch.setattr(
        gen.llm,
        "generate_answer_result",
        lambda *args, **kwargs: GenerationResult(
            answer="Bukti tidak cukup.",
            attempts=[],
        ),
    )
    record = gen.generate_one(
        {"query_id": "Q1", "query": "Q?", "category": "entity_lookup", "split": "evaluation"},
        retriever=FakeRetriever(),
        cards_by_code=cards,
    )
    assert record["response_status"] == "refusal"
    assert record["llm_used"] is True
