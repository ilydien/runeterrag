from __future__ import annotations

from benchmarks.rag.evaluate import cited_codes, is_refusal, paired_test, score_answer
from src.generation.prompt import PROMPT_VERSION, build_messages, card_context


def _card() -> dict:
    return {
        "cardCode": "01IO015",
        "name": "Yasuo",
        "type": "Unit",
        "regions": ["Ionia"],
        "cost": 3,
        "keywords": ["Quick Attack"],
        "descriptionRaw": "When I strike, deal 1 to all enemies.",
    }


def test_card_context_contains_code_and_name() -> None:
    text = card_context(_card())
    assert "01IO015" in text
    assert "Yasuo" in text
    assert "text=When I strike" in text


def test_card_context_skips_empty_fields() -> None:
    text = card_context({"cardCode": "01IO015", "name": "Yasuo"})
    assert text == "Yasuo (01IO015)"


def test_build_messages_puts_context_in_user_message() -> None:
    messages = build_messages("level 2 dari Yasuo", [_card()])
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    assert "level 2 dari Yasuo" in messages[-1]["content"]
    assert "01IO015" in messages[-1]["content"]


def test_prompt_version_is_recorded() -> None:
    assert PROMPT_VERSION.startswith("v")
    assert PROMPT_VERSION[1:].isdigit()


def test_cited_codes_parses_card_codes() -> None:
    answer = "Yasuo (01IO015) dan Steel Tempest (01IO015T2) serta (BUKAN-KODE)."
    assert cited_codes(answer) == {"01IO015", "01IO015T2"}


def test_is_refusal_detects_insufficient_evidence() -> None:
    assert is_refusal("Bukti tidak cukup untuk menjawab.")
    assert is_refusal("")
    assert not is_refusal("Kartu yang relevan adalah Yasuo (01IO015).")


def test_score_answer_flags_hallucinated_citation() -> None:
    row = {
        "query_id": "Q1",
        "category": "references",
        "split": "development",
        "answerable": True,
        "answer": "Zed (01IO009) dan kartu palsu (99ZZ999).",
        "context_codes": ["01IO009"],
        "required_evidence": ["01IO009"],
        "latency_ms": 10,
    }
    scored = score_answer(row, {"01IO009"})
    assert scored["n_cited"] == 2
    assert scored["n_grounded"] == 1
    assert scored["n_hallucinated"] == 1
    assert scored["n_invalid"] == 1
    assert scored["grounded_rate"] == 0.5
    assert scored["evidence_cited_recall"] == 1.0


def test_refusal_accuracy_for_unanswerable_query() -> None:
    row = {
        "query_id": "Q2",
        "answerable": False,
        "answer": "Bukti tidak cukup untuk pertanyaan meta seperti ini.",
        "context_codes": [],
        "required_evidence": [],
    }
    assert score_answer(row, set())["refusal_correct"] is True


def test_score_answer_accepts_dict_evidence() -> None:
    row = {
        "query_id": "Q3",
        "answerable": True,
        "answer": "Yasuo (01IO015T1)",
        "context_codes": ["01IO015", "01IO015T1"],
        "required_evidence": [
            {"card_code": "01IO015", "role": "seed"},
            {"card_code": "01IO015T1", "role": "levels_into"},
        ],
    }
    scored = score_answer(row, {"01IO015", "01IO015T1"})
    assert scored["evidence_cited_recall"] == 0.5


def test_variant_mismatch_is_separated_from_unknown_entity() -> None:
    name_of = {"01IO015": "yasuo", "01IO015T1": "yasuo", "99ZZ999": "ghost"}
    row = {
        "query_id": "Q4",
        "answerable": True,
        "answer": "Yasuo (01IO015T1) dan Ghost (99ZZ999).",
        "context_codes": ["01IO015"],
        "required_evidence": [],
    }
    scored = score_answer(row, set(name_of), name_of=name_of)
    # Versi level 2 bukan yang ada di konteks: variant mismatch.
    assert scored["n_variant_mismatch"] == 1
    # Nama yang sama sekali tidak ada di konteks: unknown entity.
    assert scored["n_unknown_entity"] == 1
    assert scored["variant_grounded_rate"] == 0.0


def test_label_precision_uses_silver_labels() -> None:
    row = {
        "query_id": "Q5",
        "answerable": True,
        "answer": "Benar (01DE012T1) dan salah (01DE012).",
        "context_codes": ["01DE012", "01DE012T1"],
        "required_evidence": [],
    }
    scored = score_answer(row, {"01DE012", "01DE012T1"}, labels={"01DE012T1"})
    assert scored["label_precision"] == 0.5
    assert scored["label_recall"] == 1.0


def test_label_precision_is_zero_without_citation() -> None:
    row = {
        "query_id": "Q6",
        "answerable": True,
        "answer": "Bukti tidak cukup.",
        "context_codes": ["01DE012"],
        "required_evidence": [],
    }
    scored = score_answer(row, {"01DE012"}, labels={"01DE012"})
    assert scored["label_precision"] == 0.0


def test_label_precision_is_none_without_labels() -> None:
    row = {
        "query_id": "Q7",
        "answerable": False,
        "answer": "Bukti tidak cukup.",
        "context_codes": [],
        "required_evidence": [],
    }
    assert score_answer(row, set(), labels=None)["label_precision"] is None


def test_annotate_cards_adds_variant_from_edges() -> None:
    from src.generation.variants import annotate_cards

    cards = [
        {"cardCode": "01DE012", "name": "Garen"},
        {"cardCode": "01DE012T1", "name": "Garen"},
    ]
    edges = [
        {
            "srcKey": "01DE012",
            "dstKey": "01DE012T1",
            "rel": "ASSOCIATED_WITH",
            "props": {"role": "LEVELS_INTO"},
        }
    ]
    annotated = annotate_cards(cards, edges)
    assert annotated[1]["variant"] == "level 2 dari Garen"
    assert "variant" not in annotated[0]


def test_annotate_cards_ignores_edges_outside_context() -> None:
    from src.generation.variants import annotate_cards

    cards = [{"cardCode": "01DE012T1", "name": "Garen"}]
    edges = [
        {
            "srcKey": "01DE012",
            "dstKey": "01DE012T1",
            "rel": "ASSOCIATED_WITH",
            "props": {"role": "LEVELS_INTO"},
        }
    ]
    assert "variant" not in annotate_cards(cards, edges)[0]


def test_card_context_renders_variant() -> None:
    card = {"cardCode": "01DE012T1", "name": "Garen", "variant": "level 2 dari Garen"}
    assert "variant=level 2 dari Garen" in card_context(card)


def test_paired_test_reports_zero_difference_for_identical_values() -> None:
    stats = paired_test([0.5, 0.6, 0.7], [0.5, 0.6, 0.7])
    assert stats["mean_diff"] == 0.0
    assert stats["sign_test_p"] == 1.0


def test_paired_test_detects_consistent_gain() -> None:
    stats = paired_test([1.0] * 10, [0.0] * 10)
    assert stats["mean_diff"] == 1.0
    assert stats["wins"] == 10
    assert stats["sign_test_p"] < 0.01
