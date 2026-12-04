from __future__ import annotations

from src.retrieval.answer import build_prompt, generate_answer

CARDS = [
    {
        "card_code": "04IO015",
        "name": "Dancing Droplet",
        "type": "Unit",
        "regions": ["Ionia"],
        "cost": 1,
        "attack": 1,
        "health": 1,
        "keywords": ["Elusive"],
    },
    {
        "card_code": "07IO049",
        "name": "Airis",
        "type": "Unit",
        "regions": ["Ionia"],
        "cost": 2,
        "attack": 1,
        "health": 1,
        "keywords": ["Elusive"],
    },
]


def test_build_prompt_includes_definition_and_cards() -> None:
    prompt = build_prompt(
        "apa itu elusive",
        CARDS,
        definition={"name": "Elusive", "description": "Can only be blocked by an Elusive unit."},
        assumptions=["kartu collectible"],
    )
    assert "Elusive: Can only be blocked" in prompt
    assert "04IO015 Dancing Droplet" in prompt
    assert "cost 1" in prompt
    assert "kartu collectible" in prompt


def test_generate_answer_keeps_only_valid_sources() -> None:
    def fake_chat(system: str, user: str) -> dict:
        assert "Dancing Droplet" in user
        return {"answer": "Jawaban.", "used_sources": ["04IO015", "XX999", 42]}

    result = generate_answer("q", CARDS, chat=fake_chat)

    assert result == {"answer": "Jawaban.", "used_sources": ["04IO015"]}


def test_generate_answer_handles_no_evidence() -> None:
    def fake_chat(system: str, user: str) -> dict:
        assert "tidak ada hasil retrieval" in user
        return {"answer": "Data tidak tersedia.", "used_sources": []}

    result = generate_answer("q", [], chat=fake_chat)

    assert result["answer"] == "Data tidak tersedia."
    assert result["used_sources"] == []
