from __future__ import annotations

import pytest

from src.common import config
from src.common.llm import LLMNotConfigured, chat_json
from src.retrieval.understanding import (
    QueryPlan,
    build_candidates,
    detect_ambiguity,
    extract_plan,
    validate_plan,
)

CATALOG = {
    "types": ["Unit", "Spell"],
    "supertypes": ["Champion"],
    "regions": ["Ionia", "Freljord"],
    "keywords_list": ["Elusive", "Fearsome", "Immobile", "Can't Block"],
    "subtypes": ["DRAGON"],
    "formats": ["Standard", "Eternal"],
    "sets": ["Set1"],
    "rarities": ["COMMON", "RARE"],
    "spell_speeds": ["Burst", "Fast", "Slow"],
    "keywords": {
        "Elusive": "Can only be blocked by an Elusive unit.",
        "Fearsome": "Can only be blocked by enemies with 3 or more Power.",
        "Immobile": "Can't attack or block.",
        "Can't Block": "Can't block.",
    },
    "vocab": {"Blade Dance": "Start a free attack with that many summoned Blades."},
    "card_codes": {"01IO015", "01IO015T1"},
    "cards_by_code": {
        "01IO015": {"name": "Yasuo", "type": "Unit", "regions": ["Ionia"], "cost": 4},
        "01IO015T1": {"name": "Yasuo", "type": "Unit", "regions": ["Ionia"], "cost": 4},
    },
    "card_aliases": {"yasuo": ["01IO015", "01IO015T1"]},
    "keyword_aliases": {
        "elusive": "Elusive",
        "fearsome": "Fearsome",
        "immobile": "Immobile",
    },
    "vocab_aliases": {"blade dance": "Blade Dance"},
    "region_aliases": {"ionia": "Ionia"},
}


def test_validate_plan_canonicalizes_and_drops_unknown() -> None:
    plan = validate_plan(
        {
            "intent": "list",
            "filters": {"type": "unit", "min_attack": 3, "bogus": 1},
            "exclude_keywords": ["immobile"],
            "entities": [{"kind": "card", "card_code": "01IO015"}],
            "assumptions": ["Fearsome butuh Power >= 3"],
        },
        CATALOG,
    )
    assert plan.filters == {"type": "Unit", "min_attack": 3}
    assert plan.exclude_keywords == ["Immobile"]
    assert plan.entities[0]["card_code"] == "01IO015"
    assert any("bogus" in note for note in plan.assumptions)


def test_validate_plan_clamps_and_rejects_invalid_enum() -> None:
    plan = validate_plan(
        {"filters": {"max_cost": 99, "region": "Narnia", "collectible": "yes"}},
        CATALOG,
    )
    assert plan.filters == {"max_cost": 17}
    assert any("Narnia" in note for note in plan.assumptions)
    assert any("collectible" in note for note in plan.assumptions)


def test_validate_plan_keeps_clarification() -> None:
    clarification = [{"question": "Yasuo versi mana?", "options": [{"label": "Level 1"}]}]
    plan = validate_plan({"needs_clarification": clarification}, CATALOG)
    assert plan.needs_clarification == clarification


def test_build_candidates_grounds_keyword_region_and_cards() -> None:
    candidates = build_candidates("Apakah Yasuo fearsome di Ionia?", CATALOG)
    kinds = {(item["kind"], item.get("name")) for item in candidates}
    codes = {item.get("card_code") for item in candidates if item["kind"] == "card"}
    assert ("keyword", "Fearsome") in kinds
    assert ("region", "Ionia") in kinds
    assert {"01IO015", "01IO015T1"} <= codes


def test_extract_plan_uses_candidates_and_validates() -> None:
    captured: dict[str, str] = {}

    def fake_chat(system: str, user: str) -> dict:
        captured["prompt"] = system
        return {
            "intent": "list",
            "filters": {"type": "Unit", "min_attack": 3},
            "exclude_keywords": ["Immobile", "Can't Block"],
            "entities": [{"kind": "keyword", "name": "Fearsome"}],
            "assumptions": ["3 or more Power -> min_attack=3"],
        }

    plan = extract_plan(
        "kartu mana saja yang bisa memblok fearsome",
        chat=fake_chat,
        catalog=CATALOG,
    )

    assert "Fearsome" in captured["prompt"]
    assert plan.filters == {"type": "Unit", "min_attack": 3}
    assert plan.exclude_keywords == ["Immobile", "Can't Block"]
    assert plan.entities == [{"kind": "keyword", "name": "Fearsome"}]


def test_detect_ambiguity_asks_for_duplicate_name() -> None:
    plan = QueryPlan()
    detect_ambiguity("Yasuo", plan, CATALOG)

    assert plan.needs_clarification is not None
    options = plan.needs_clarification[0]["options"]
    assert {option["card_code"] for option in options} == {"01IO015", "01IO015T1"}


def test_detect_ambiguity_skips_when_base_champion() -> None:
    plan = QueryPlan(filters={"is_base_champion": True})
    detect_ambiguity("Yasuo", plan, CATALOG)
    assert plan.needs_clarification is None


def test_chat_json_requires_configuration(monkeypatch) -> None:
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    monkeypatch.setattr(config, "LLM_MODEL", "")
    with pytest.raises(LLMNotConfigured):
        chat_json("system", "user")
