from __future__ import annotations

from src.retrieval.intent import classify_intent, parse_query_filters


def test_parse_region_keyword_and_cost() -> None:
    filters = parse_query_filters("Ionia elusive cost <= 2")
    assert filters["region"] == "Ionia"
    assert filters["keyword"] == "Elusive"
    assert filters["max_cost"] == 2


def test_parse_type_and_region() -> None:
    filters = parse_query_filters("spell dari Freljord")
    assert filters["region"] == "Freljord"
    assert filters["type"] == "Spell"


def test_plain_query_has_no_structural_filter() -> None:
    assert parse_query_filters("kartu yang membekukan musuh terkuat") == {}
    assert parse_query_filters("Yasuo") == {}


def test_classify_structured_filter() -> None:
    decision = classify_intent("unit Ionia dengan cost maksimal 2")
    assert decision["intent"] == "structured"
    assert decision["filters"]["region"] == "Ionia"


def test_classify_keyword_filter_keeps_keyword() -> None:
    decision = classify_intent("kartu dengan keyword Stun")
    assert decision["intent"] == "structured"
    assert decision["filters"]["keyword"] == "Stun"


def test_classify_semantic_effect_is_not_a_keyword_filter() -> None:
    # "membuat musuh stun" adalah efek, bukan filter keyword Stun.
    decision = classify_intent("kartu yang membuat musuh stun")
    assert decision["intent"] == "semantic"
    assert decision["filters"] == {}


def test_classify_mixed_keeps_only_structural_filters() -> None:
    decision = classify_intent("unit Ionia murah yang membekukan musuh")
    assert decision["intent"] == "mixed"
    assert decision["filters"].get("region") == "Ionia"
    assert "keyword" not in decision["filters"]


def test_classify_references_resolves_target() -> None:
    decision = classify_intent("kartu yang menyebut Living Shadow")
    assert decision["intent"] == "references"
    assert decision["target_code"] == "01IO009T1"
    assert decision["filters"] == {}


def test_classify_level_up_prefers_base_champion() -> None:
    decision = classify_intent("level 2 dari Yasuo")
    assert decision["intent"] == "level_up"
    assert decision["target_code"] == "01IO015"


def test_classify_champion_spell() -> None:
    decision = classify_intent("spell champion dari Yasuo")
    assert decision["intent"] == "champion_spell"
    assert decision["target_code"] == "01IO015"


def test_classify_out_of_scope() -> None:
    assert classify_intent("counter deck Lurk")["intent"] == "out_of_scope"
    assert classify_intent("win rate Braum Zoe")["intent"] == "out_of_scope"
