from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from benchmarks.v04.corpus import matches_filters
from benchmarks.v04.schema import label
from benchmarks.v05.annotation import (
    MissingJudgmentsError,
    annotate_batch,
    annotate_semantic,
    run_pilot,
    validate_response,
)
from benchmarks.v05.build import (
    EmptyMixedError,
    V04_QUERIES,
    assemble_records,
    derive_mixed_labels,
    load_objective_records,
    mixed_record,
    read_jsonl,
    semantic_record,
    validate_v05,
)
from benchmarks.v05.cache import BatchCheckpoint, content_key
from benchmarks.v05.context import negative_audit_indices
from benchmarks.v05.specs import (
    MIXED_CONSTRAINTS,
    SEMANTIC_SPECS,
    constraint_description,
    mixed_query_text,
    validate_specs,
)


@pytest.fixture(scope="module")
def corpus():
    from benchmarks.v04.corpus import load_corpus

    return load_corpus()


@pytest.fixture(scope="module")
def objective():
    return load_objective_records()


def _card_for_constraint(corpus, constraint, *, exclude: set[str] | None = None):
    exclude = exclude or set()
    for card in corpus.cards:
        code = str(card.get("cardCode") or "")
        if code and code not in exclude and matches_filters(card, constraint):
            return card
    raise AssertionError(f"tidak ada kartu untuk {constraint}")


def _card_outside_constraint(corpus, constraint, *, exclude: set[str]):
    for card in corpus.cards:
        code = str(card.get("cardCode") or "")
        if code and code not in exclude and not matches_filters(card, constraint):
            return card
    raise AssertionError(f"tidak ada kartu di luar {constraint}")


def _synthetic_semantic_records(corpus):
    records = []
    used: set[str] = set()
    for index, spec in enumerate(SEMANTIC_SPECS, start=1):
        constraint = MIXED_CONSTRAINTS[f"MIX{index:02d}"]
        inside = _card_for_constraint(corpus, constraint, exclude=used)
        used.add(str(inside["cardCode"]))
        outside = _card_outside_constraint(corpus, constraint, exclude=used)
        used.add(str(outside["cardCode"]))
        labels = [
            label(str(inside["cardCode"]), method="llm_annotation", evidence={"reason": "inside"}),
            label(str(outside["cardCode"]), method="llm_annotation", evidence={"reason": "outside"}),
        ]
        records.append(
            semantic_record(
                spec,
                {
                    "labels": labels,
                    "assessed_cards": len(corpus.cards),
                    "positive": 2,
                    "negative": len(corpus.cards) - 2,
                    "batches": 36,
                    "cached_batches": 0,
                    "batch_size": 70,
                    "model": "mock",
                    "prompt_version": "v05-test",
                    "negative_audit_size": 0,
                },
            )
        )
    return records


def _dataset(corpus, objective):
    semantic = _synthetic_semantic_records(corpus)
    mixed = [
        mixed_record(
            semantic[index],
            SEMANTIC_SPECS[index],
            MIXED_CONSTRAINTS[f"MIX{index + 1:02d}"],
            corpus,
        )
        for index in range(len(SEMANTIC_SPECS))
    ]
    records = assemble_records(objective, semantic, corpus)
    assert len(mixed) == 20
    return records, semantic, mixed


def test_specs_are_consistent():
    assert validate_specs() == []
    assert len(SEMANTIC_SPECS) == 20


def test_dataset_has_120_queries_and_20_per_category(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    assert len(records) == 120
    counts = {}
    for record in records:
        counts[record["category"]] = counts.get(record["category"], 0) + 1
    assert counts == {
        "entity_lookup": 20,
        "structured_filter": 20,
        "relational": 20,
        "multi_hop": 20,
        "semantic": 20,
        "mixed": 20,
    }


def test_objective_queries_are_unchanged(corpus, objective):
    reference = {
        record["query_id"]: record
        for record in read_jsonl(V04_QUERIES)
        if record["category"] in {"entity_lookup", "structured_filter", "relational", "multi_hop"}
    }
    records, _, _ = _dataset(corpus, objective)
    for record in records:
        if record["category"] in reference:
            assert record == reference[record["query_id"]]


def test_every_pair_matches_and_shares_split(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    pairs: dict[str, list[dict]] = {}
    for record in records:
        if record["category"] in {"semantic", "mixed"}:
            pairs.setdefault(record["pair_id"], []).append(record)
    assert len(pairs) == 20
    for pair_id, rows in pairs.items():
        assert len(rows) == 2
        assert {row["category"] for row in rows} == {"semantic", "mixed"}
        assert len({row["split"] for row in rows}) == 1
        semantic = next(row for row in rows if row["category"] == "semantic")
        mixed = next(row for row in rows if row["category"] == "mixed")
        assert mixed["query_id"] == f"MIX{semantic['query_id'][3:]}"
        assert mixed["pair_id"] == pair_id


def test_mixed_qrels_are_exact_intersection(corpus, objective):
    records, semantic, mixed = _dataset(corpus, objective)
    by_semantic = {record["query_id"]: record for record in semantic}
    for record in mixed:
        pair = record["annotation"]["semantic_pair"]
        constraint = record["annotation"]["hard_filters"]
        allowed = {
            str(card["cardCode"])
            for card in corpus.filter_cards(constraint)
            if card.get("cardCode")
        }
        semantic_codes = {
            str(item["card_code"]) for item in by_semantic[pair]["silver_labels"]
        }
        assert {str(item["card_code"]) for item in record["silver_labels"]} == (
            semantic_codes & allowed
        )
        assert record["silver_labels"]


def test_each_category_has_14_development_and_6_evaluation(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    for category in {
        "entity_lookup",
        "structured_filter",
        "relational",
        "multi_hop",
        "semantic",
        "mixed",
    }:
        rows = [record for record in records if record["category"] == category]
        assert sum(record["split"] == "development" for record in rows) == 14
        assert sum(record["split"] == "evaluation" for record in rows) == 6


def test_validation_rejects_incomplete_semantic_coverage(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    errors, _ = validate_v05(records, corpus, objective_reference=objective)
    assert errors == []
    target = next(record for record in records if record["category"] == "semantic")
    target["annotation"]["assessed_cards"] = len(corpus.cards) - 1
    errors, _ = validate_v05(records, corpus, objective_reference=objective)
    assert any("assessed_cards" in error for error in errors)


def test_validation_rejects_mixed_intersection_drift(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    mixed = next(record for record in records if record["category"] == "mixed")
    pair = next(
        record
        for record in records
        if record["category"] == "semantic"
        and record["query_id"] == mixed["annotation"]["semantic_pair"]
    )
    removed = mixed["silver_labels"][0]["card_code"]
    pair["silver_labels"] = [
        item for item in pair["silver_labels"] if item["card_code"] != removed
    ]
    errors, _ = validate_v05(records, corpus, objective_reference=objective)
    assert any("irisan" in error for error in errors)


def test_validation_rejects_changed_objective_record(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    target = next(record for record in records if record["category"] == "entity_lookup")
    target["query"] = target["query"] + " ubah"
    errors, _ = validate_v05(records, corpus, objective_reference=objective)
    assert any("query objektif berubah" in error for error in errors)


def test_validation_rejects_criteria_and_constraint_drift(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    semantic = next(record for record in records if record["category"] == "semantic")
    semantic["annotation"]["inclusion_criteria"] += " tambahan"
    errors, _ = validate_v05(records, corpus, objective_reference=objective)
    assert any("inclusion berbeda" in error for error in errors)

    records, _, _ = _dataset(corpus, objective)
    mixed = next(record for record in records if record["category"] == "mixed")
    mixed["annotation"]["hard_filters"] = {"region": "Noxus"}
    errors, _ = validate_v05(records, corpus, objective_reference=objective)
    assert any("hard_filters berbeda" in error for error in errors)


def test_missing_mixed_intersection_fails_loudly(corpus):
    semantic = [
        label("01FR001", method="llm_annotation", evidence={"reason": "test"}),
    ]
    with pytest.raises(EmptyMixedError):
        derive_mixed_labels(
            semantic,
            {"region": "Noxus"},
            corpus,
            mixed_id="MIX02",
        )


def test_response_validation_accepts_complete_payload():
    payload = {
        "judgments": [
            {"i": 0, "r": 0},
            {"i": 1, "r": 1, "reason": "explicit"},
            {"i": 2, "r": 0},
        ]
    }
    rows = validate_response(payload, 3, set())
    assert [row["r"] for row in rows] == [0, 1, 0]


def test_response_validation_rejects_missing_index():
    payload = {"judgments": [{"i": 0, "r": 0}, {"i": 1, "r": 0}]}
    with pytest.raises(MissingJudgmentsError):
        validate_response(payload, 3, set())


def test_response_validation_rejects_duplicate_and_extra_indices():
    with pytest.raises(Exception):
        validate_response({"judgments": [{"i": 0, "r": 0}, {"i": 0, "r": 0}]}, 2, set())
    with pytest.raises(Exception):
        validate_response({"judgments": [{"i": 0, "r": 0}, {"i": 2, "r": 0}]}, 2, set())


def test_response_validation_rejects_invalid_value_and_missing_reason():
    with pytest.raises(Exception):
        validate_response({"judgments": [{"i": 0, "r": 2}]}, 1, set())
    with pytest.raises(Exception):
        validate_response({"judgments": [{"i": 0, "r": 1}]}, 1, set())


def test_negative_audit_requires_reason_only_when_designated():
    with pytest.raises(Exception):
        validate_response({"judgments": [{"i": 0, "r": 0}]}, 1, {0})
    rows = validate_response({"judgments": [{"i": 0, "r": 0}]}, 1, set())
    assert rows[0]["reason"] == ""


def test_cache_key_changes_when_criteria_change():
    spec = SEMANTIC_SPECS[0]
    cards = [{"cardCode": "A", "name": "A", "descriptionRaw": "x"}]
    base = content_key(spec, cards, model="m", prompt_version="p")
    changed = dataclasses.replace(spec, inclusion=spec.inclusion + " tambahan")
    assert content_key(changed, cards, model="m", prompt_version="p") != base
    assert content_key(spec, cards, model="m2", prompt_version="p") != base
    assert content_key(spec, cards, model="m", prompt_version="p2") != base


def test_checkpoint_rejects_contract_mismatch(tmp_path):
    checkpoint = BatchCheckpoint(tmp_path)
    key = "abc"
    checkpoint.save(
        "SEM01",
        key,
        {"key": key, "contract": "lain", "spec_id": "SEM01", "judgments": []},
    )
    assert checkpoint.load("SEM01", key) is None


class FakeClient:
    model = "mock-model"

    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def chat_json(self, messages, validate, *, stage, max_tokens=8000):
        self.calls += 1
        return validate(self.payload)


def _small_corpus(cards):
    class Small:
        pass

    small = Small()
    small.cards = cards
    return small


def test_annotate_batch_saves_and_reuses_checkpoint(tmp_path):
    spec = SEMANTIC_SPECS[0]
    cards = [
        {"cardCode": "A", "descriptionRaw": "Frostbite an enemy."},
        {"cardCode": "B", "descriptionRaw": "Stun an enemy."},
    ]
    payload = {
        "judgments": [
            {"i": 0, "r": 1, "reason": "Frostbite."},
            {"i": 1, "r": 0, "reason": "Stun is excluded."},
        ]
    }
    client = FakeClient(payload)
    checkpoint = BatchCheckpoint(tmp_path)
    first = annotate_batch(
        spec, cards, batch_index=0, client=client, checkpoint=checkpoint, audit_path=None
    )
    assert client.calls == 1
    assert first["cached"] is False
    second = annotate_batch(
        spec, cards, batch_index=0, client=client, checkpoint=checkpoint, audit_path=None
    )
    assert client.calls == 1
    assert second["cached"] is True


def test_annotate_semantic_maps_indices_to_card_codes(tmp_path):
    spec = SEMANTIC_SPECS[0]
    cards = [
        {"cardCode": f"C{i}", "descriptionRaw": ""}
        for i in range(5)
    ]

    class Client:
        model = "mock"

        def chat_json(self, messages, validate, *, stage, max_tokens=8000):
            n = len(json.loads(messages[1]["content"].split("\n\n")[-1])["cards"])
            return validate({
                "judgments": [
                    {"i": i, "r": 1 if i == 0 else 0, **({"reason": "test"} if i == 0 else {})}
                    for i in range(n)
                ]
            })

    result = annotate_semantic(
        [spec],
        _small_corpus(cards),
        Client(),
        checkpoint=BatchCheckpoint(tmp_path),
        batch_size=2,
        max_workers=4,
        audit_path=None,
    )
    assert result[spec.spec_id]["assessed_cards"] == 5
    assert [item["card_code"] for item in result[spec.spec_id]["labels"]] == [
        "C0",
        "C2",
        "C4",
    ]


def test_annotate_semantic_writes_full_audit(tmp_path):
    spec = SEMANTIC_SPECS[0]
    cards = [{"cardCode": f"C{i}", "descriptionRaw": ""} for i in range(3)]

    class Client:
        model = "mock"

        def chat_json(self, messages, validate, *, stage, max_tokens=8000):
            n = len(json.loads(messages[1]["content"].split("\n\n")[-1])["cards"])
            return validate(
                {
                    "judgments": [
                        {"i": i, "r": 1 if i == 0 else 0, **({"reason": "x"} if i == 0 else {})}
                        for i in range(n)
                    ]
                }
            )

    audit_path = tmp_path / "audit" / "semantic_judgments.jsonl"
    annotate_semantic(
        [spec],
        _small_corpus(cards),
        Client(),
        checkpoint=BatchCheckpoint(tmp_path / "checkpoints"),
        batch_size=2,
        max_workers=2,
        audit_path=audit_path,
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "audit" / f"{spec.spec_id}_judgments.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert len(rows) == 3
    assert {row["r"] for row in rows} == {0, 1}


def test_pilot_uses_bounded_corpus(tmp_path):
    spec = SEMANTIC_SPECS[0]
    cards = [{"cardCode": f"C{i}", "descriptionRaw": ""} for i in range(5)]

    class Client:
        model = "mock"

        def chat_json(self, messages, validate, *, stage, max_tokens=8000):
            n = len(json.loads(messages[1]["content"].split("\n\n")[-1])["cards"])
            return validate(
                {
                    "judgments": [
                        {"i": i, "r": 1 if i == 0 else 0, **({"reason": "x"} if i == 0 else {})}
                        for i in range(n)
                    ]
                }
            )

    rows = run_pilot(
        [spec],
        _small_corpus(cards),
        Client(),
        checkpoint=BatchCheckpoint(tmp_path),
        batch_sizes=(2,),
        pilot_cards=3,
        audit_path=None,
    )
    assert rows[0]["cards"] == 3
    assert rows[0]["batch_size"] == 2


def test_audit_indices_are_deterministic():
    spec = SEMANTIC_SPECS[0]
    cards = [
        {"descriptionRaw": "Stun an enemy."},
        {"descriptionRaw": "Frostbite an enemy."},
    ]
    assert negative_audit_indices(cards, spec) == [0]


def test_no_oracle_filters_at_top_level(corpus, objective):
    records, _, _ = _dataset(corpus, objective)
    for record in records:
        for field in ("filters", "reference_filters", "required_evidence"):
            assert field not in record


def test_mixed_query_text_keeps_semantic_body():
    spec = SEMANTIC_SPECS[0]
    constraint = MIXED_CONSTRAINTS["MIX01"]
    text = mixed_query_text(spec.query, constraint)
    assert spec.query[:1].lower() + spec.query[1:] in text
    assert constraint_description(constraint) == "region=Freljord"
