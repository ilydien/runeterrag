from __future__ import annotations

from types import SimpleNamespace

from src.answer import evaluated
from src.api.llm import GenerationResult


class FakeRetriever:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def retrieve(self, query, mode):
        return SimpleNamespace(
            cards=[
                {
                    "cardCode": "01IO001",
                    "name": "Test Card",
                    "type": "Unit",
                    "regions": ["Ionia"],
                    "rarity": "COMMON",
                    "set": "Set1",
                    "setDisplayName": "Foundations",
                    "attack": 0,
                    "health": 0,
                    "descriptionRaw": "Text.",
                }
            ],
            codes=["01IO001"],
            meta=lambda: {"retrieval_mode": mode, "retrieved_count": 1},
        )


def test_answer_query_evaluated_uses_cards_and_canonical_context(monkeypatch):
    monkeypatch.setattr(evaluated, "plan_query", lambda *args, **kwargs: SimpleNamespace(operation="filter", answer_type="list", filters={}))
    monkeypatch.setattr(evaluated, "EvaluatedRetriever", FakeRetriever)
    monkeypatch.setattr(
        evaluated.llm,
        "generate_answer_result",
        lambda *args, **kwargs: GenerationResult(answer="Test Card (01IO001).", attempts=[]),
    )
    result = evaluated.answer_query_evaluated(
        "q", driver=object(), qdrant=object(), graph_provider=object(), retrieval_mode="hybrid"
    )
    assert result.answer == "Test Card (01IO001)."
    assert result.response_status == "normal"
    assert result.context_count == 1
    assert any("rarity=COMMON" in context for context in result.contexts)
    assert result.citations == ["01IO001"]


def test_answer_query_evaluated_fallback_is_explicit(monkeypatch):
    monkeypatch.setattr(evaluated, "plan_query", lambda *args, **kwargs: SimpleNamespace(operation="semantic", answer_type="semantic", filters={}))
    monkeypatch.setattr(evaluated, "EvaluatedRetriever", FakeRetriever)
    monkeypatch.setattr(
        evaluated.llm,
        "generate_answer_result",
        lambda *args, **kwargs: GenerationResult(answer=None, error="offline"),
    )
    result = evaluated.answer_query_evaluated(
        "q", driver=None, qdrant=object(), graph_provider=object(), retrieval_mode="vector"
    )
    assert result.response_status == "fallback"
    assert result.llm_used is False
    assert "belum diverifikasi generator" in result.answer


def test_answer_query_evaluated_refusal_skips_retrieval(monkeypatch):
    monkeypatch.setattr(evaluated, "plan_query", lambda *args, **kwargs: SimpleNamespace(operation="refusal", answer_type="refusal", filters={}))
    result = evaluated.answer_query_evaluated(
        "q", driver=None, qdrant=object(), graph_provider=object(), retrieval_mode="graph"
    )
    assert result.response_status == "refusal"
    assert result.cards == []
    assert result.answer == "Bukti tidak cukup."


def test_definition_injects_official_context_and_keeps_retrieval(monkeypatch):
    monkeypatch.setattr(
        evaluated,
        "plan_query",
        lambda *args, **kwargs: SimpleNamespace(
            operation="definition", answer_type="definition", filters={}
        ),
    )
    monkeypatch.setattr(evaluated, "EvaluatedRetriever", FakeRetriever)
    captured = {}

    def fake_generate(query, cards, **kwargs):
        captured["query"] = query
        captured["context_text"] = kwargs.get("context_text")
        return GenerationResult(answer="Fearsome adalah keyword.", attempts=[])

    monkeypatch.setattr(evaluated.llm, "generate_answer_result", fake_generate)
    result = evaluated.answer_query_evaluated(
        "apa itu fearsome",
        driver=object(),
        qdrant=object(),
        graph_provider=object(),
        retrieval_mode="hybrid",
    )
    assert "Fearsome" in (captured["context_text"] or "")
    assert any("Fearsome" in context for context in result.contexts)
    assert result.cards
    assert result.response_status == "normal"


def test_definition_fallback_is_deterministic(monkeypatch):
    monkeypatch.setattr(
        evaluated,
        "plan_query",
        lambda *args, **kwargs: SimpleNamespace(
            operation="definition", answer_type="definition", filters={}
        ),
    )
    monkeypatch.setattr(evaluated, "EvaluatedRetriever", FakeRetriever)
    monkeypatch.setattr(
        evaluated.llm,
        "generate_answer_result",
        lambda *args, **kwargs: GenerationResult(answer=None, error="offline"),
    )
    result = evaluated.answer_query_evaluated(
        "apa itu fearsome",
        driver=object(),
        qdrant=object(),
        graph_provider=object(),
        retrieval_mode="vector",
    )
    assert result.answer.startswith("Fearsome adalah keyword")
    assert result.response_status == "normal"
    assert result.llm_used is False


def test_definition_alias_handles_atune():
    from src.generation.definitions import definition_answer

    answer = definition_answer("apa itu atune")
    assert answer is not None
    assert "Attune" in answer
