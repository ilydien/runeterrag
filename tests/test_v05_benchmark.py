from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.v04.corpus import matches_filters
from benchmarks.v04.schema import label
from benchmarks.v05.annotation import (
    MissingJudgmentsError,
    annotate_batch,
    FULL_ANNOTATION_BATCH_SIZE,
    annotate_semantic,
    pilot_sample,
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
from benchmarks.v05.cache import ANNOTATION_CONTRACT, BatchCheckpoint, content_key
from benchmarks.v05.context import negative_audit_indices
from benchmarks.v05.verify import apply_corrections, review_queue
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


def test_cache_key_uses_actual_messages_model_and_temperature():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]
    base = content_key(messages, model="m", temperature=0.0)
    assert content_key(
        [dict(message) for message in messages], model="m", temperature=0.0
    ) == base
    assert content_key(messages, model="m2", temperature=0.0) != base
    assert content_key(messages, model="m", temperature=0.2) != base
    changed = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user changed"},
    ]
    assert content_key(changed, model="m", temperature=0.0) != base


def _payload(key, codes, judgments, *, contract=ANNOTATION_CONTRACT):
    return {
        "key": key,
        "contract": contract,
        "spec_id": "SEM01",
        "model": "m",
        "temperature": 0.0,
        "card_codes": codes,
        "judgments": judgments,
    }


def test_checkpoint_validation_rejects_bad_payloads(tmp_path):
    checkpoint = BatchCheckpoint(tmp_path)
    key = "k"
    codes = ["A", "B"]
    valid = [
        {"i": 0, "r": 1, "reason": "ok"},
        {"i": 1, "r": 0, "reason": "excluded"},
    ]
    checkpoint.save("SEM01", key, _payload(key, codes, valid))
    loaded = checkpoint.load(
        "SEM01",
        key,
        card_codes=codes,
        negative_audit_indices={1},
        model="m",
        temperature=0.0,
    )
    assert loaded is not None

    cases = [
        [{"i": 0, "r": 1, "reason": "ok"}],
        [{"i": 0, "r": 1, "reason": "ok"}, {"i": 1, "r": 2, "reason": "x"}],
        [{"i": 0, "r": 1}, {"i": 1, "r": 0, "reason": "x"}],
        [{"i": 0, "r": 1, "reason": "ok"}, {"i": 1, "r": 0}],
    ]
    for judgments in cases:
        checkpoint.save("SEM01", key, _payload(key, codes, judgments))
        assert (
            checkpoint.load(
                "SEM01",
                key,
                card_codes=codes,
                negative_audit_indices={1},
                model="m",
                temperature=0.0,
            )
            is None
        )

    checkpoint.save("SEM01", key, _payload(key, codes, valid))
    assert (
        checkpoint.load(
            "SEM01",
            key,
            card_codes=["A", "C"],
            negative_audit_indices={1},
            model="m",
            temperature=0.0,
        )
        is None
    )


def test_checkpoint_rejects_contract_or_model_mismatch(tmp_path):
    checkpoint = BatchCheckpoint(tmp_path)
    key = "abc"
    codes = ["A"]
    judgments = [{"i": 0, "r": 0, "reason": ""}]
    checkpoint.save("SEM01", key, _payload(key, codes, judgments, contract="lain"))
    assert (
        checkpoint.load(
            "SEM01",
            key,
            card_codes=codes,
            negative_audit_indices=set(),
            model="m",
            temperature=0.0,
        )
        is None
    )
    checkpoint.save("SEM01", key, _payload(key, codes, judgments))
    assert (
        checkpoint.load(
            "SEM01",
            key,
            card_codes=codes,
            negative_audit_indices=set(),
            model="m2",
            temperature=0.0,
        )
        is None
    )


class FakeClient:
    model = "mock-model"
    temperature = 0.0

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
        temperature = 0.0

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
    assert result[spec.spec_id]["model"] == "mock"
    assert result[spec.spec_id]["temperature"] == 0.0
    assert result[spec.spec_id]["prompt_version"]
    assert [item["card_code"] for item in result[spec.spec_id]["labels"]] == [
        "C0",
        "C2",
        "C4",
    ]
    metadata = semantic_record(spec, result[spec.spec_id])["annotation"]
    assert metadata["model"] == "mock"
    assert metadata["prompt_version"] == result[spec.spec_id]["prompt_version"]


def test_annotate_semantic_writes_full_audit(tmp_path):
    spec = SEMANTIC_SPECS[0]
    cards = [{"cardCode": f"C{i}", "descriptionRaw": ""} for i in range(3)]

    class Client:
        model = "mock"
        temperature = 0.0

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


def test_pilot_uses_same_bounded_sample_and_separate_artifacts(tmp_path):
    spec = SEMANTIC_SPECS[0]
    cards = [{"cardCode": f"C{i:02d}", "descriptionRaw": ""} for i in range(10)]

    class Client:
        model = "mock"
        temperature = 0.0

        def chat_json(self, messages, validate, *, stage, max_tokens=8000):
            payload = json.loads(messages[1]["content"].split("\n\n")[-1])
            judgments = []
            for card in payload["cards"]:
                positive = card["card_code"].endswith("0")
                judgments.append(
                    {
                        "i": card["i"],
                        "r": 1 if positive else 0,
                        **({"reason": "ends with zero"} if positive else {}),
                    }
                )
            return validate({"judgments": judgments})

    result = run_pilot(
        [spec],
        _small_corpus(cards),
        Client(),
        root=tmp_path,
        batch_sizes=(2, 3),
        pilot_cards=4,
        seed=7,
    )
    assert result["pilot_cards"] == 4
    assert len(result["configs"]) == 2
    assert [row["batch_size"] for row in result["configs"]] == [2, 3]
    assert all(row["cards"] == 4 for row in result["configs"])
    assert all(row["requests"] > 0 for row in result["configs"])
    assert result["compared_cards"] == 4
    assert result["changed_cards"] == 0
    cached = run_pilot(
        [spec],
        _small_corpus(cards),
        Client(),
        root=tmp_path,
        batch_sizes=(2, 3),
        pilot_cards=4,
        seed=7,
    )
    assert all(row["requests"] == 0 for row in cached["configs"])
    assert (tmp_path / "checkpoints" / "b2").exists()
    assert (tmp_path / "checkpoints" / "b3").exists()
    assert (tmp_path / "audit" / "b2").exists()
    assert (tmp_path / "audit" / "b3").exists()


def test_full_annotation_batch_size_is_140():
    assert FULL_ANNOTATION_BATCH_SIZE == 140


def test_sem08_allows_general_targets():
    spec = SEMANTIC_SPECS[7]
    assert "a unit or landmark" in spec.inclusion
    assert "Target tidak harus secara eksklusif" in spec.operational_limits[0]
    assert "Capture" in spec.exclusion


def test_sem08_card_code_is_not_hardcoded():
    for path in Path("benchmarks/v05").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "06MT034" not in text
        assert "06NX014" not in text
        assert "Disintegrate" not in text


def test_sem08_excludes_damage_triggered_kill():
    spec = SEMANTIC_SPECS[7]
    limits = " ".join(spec.operational_limits)
    assert "when it takes damage, kill it" in limits
    assert "tetap bergantung pada damage" in limits
    assert "tidak memenuhi kriteria relevansi" in limits


def test_pilot_sample_is_deterministic(corpus):
    first = pilot_sample(corpus, pilot_cards=420, seed=13)
    second = pilot_sample(corpus, pilot_cards=420, seed=13)
    other = pilot_sample(corpus, pilot_cards=420, seed=14)
    assert len(first) == 420
    assert [card["cardCode"] for card in first] == [
        card["cardCode"] for card in second
    ]
    assert [card["cardCode"] for card in first] != [
        card["cardCode"] for card in other
    ]


def test_targeted_sem08_pilot_uses_same_sample_and_separate_artifacts(corpus, tmp_path):
    class Client:
        model = "mock"
        temperature = 0.0

        def chat_json(self, messages, validate, *, stage, max_tokens=8000):
            payload = json.loads(messages[1]["content"].split("\n\n")[-1])
            audit = set(payload["negative_audit_candidate_indices"])
            judgments = []
            for card in payload["cards"]:
                judgments.append(
                    {
                        "i": card["i"],
                        "r": 0,
                        **({"reason": "negative audit"} if card["i"] in audit else {}),
                    }
                )
            return validate({"judgments": judgments})

    result = run_pilot(
        [SEMANTIC_SPECS[7]],
        corpus,
        Client(),
        root=tmp_path / "pilot_sem08",
        batch_sizes=(140,),
        pilot_cards=420,
        seed=13,
    )
    assert result["pilot_cards"] == 420
    assert result["sample_card_codes"] == [
        card["cardCode"] for card in pilot_sample(corpus, pilot_cards=420, seed=13)
    ]
    assert result["configs"][0]["requests"] == 3
    assert result["configs"][0]["cards"] == 420
    assert (tmp_path / "pilot_sem08" / "audit" / "b140" / "SEM08_judgments.jsonl").exists()
    assert not (tmp_path / "pilot_sem08" / "audit" / "b140" / "SEM01_judgments.jsonl").exists()


def test_sem03_accepts_implicit_own_deck_draw():
    spec = SEMANTIC_SPECS[2]
    assert "tidak menyebut deck" in spec.inclusion.lower()
    assert "Nab" in spec.exclusion


def test_review_queue_prioritizes_audit_negative_and_includes_card_details(corpus, tmp_path):
    record = {
        "query_id": "SEM01",
        "pair_id": "PAIR01",
        "query": SEMANTIC_SPECS[0].query,
        "category": "semantic",
        "annotation": {
            "inclusion_criteria": SEMANTIC_SPECS[0].inclusion,
            "exclusion_criteria": SEMANTIC_SPECS[0].exclusion,
            "positive": 5,
            "negative": 5,
        },
        "silver_labels": [],
        "verification": {"status": "unverified"},
    }
    positives = ["01FR001", "01FR011", "01FR030", "01FR042", "01FR055"]
    negatives_cue = ["01NX046"]
    negatives_other = ["01DE032", "01IO022", "01PZ026", "02BW056"]
    rows = [
        {"card_code": code, "r": 1, "reason": "Frostbite."} for code in positives
    ] + [
        {"card_code": code, "r": 0, "reason": "Stun is excluded."}
        for code in negatives_cue
    ] + [
        {"card_code": code, "r": 0, "reason": ""} for code in negatives_other
    ]
    (tmp_path / "SEM01_judgments.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n"
    )
    queue = review_queue([record], corpus, audit_dir=tmp_path)
    assert len(queue) == 1
    item = queue[0]
    assert len(item["sample_positive"]) == 3
    assert len(item["sample_negative"]) == 3
    assert item["sample_negative"][0]["card_code"] == "01NX046"
    assert item["sample_negative"][0]["audit_cue"] is True
    assert item["sample_negative"][0]["reason"] == "Stun is excluded."
    assert item["sample_positive"][0]["text"]
    assert item["inclusion_criteria"] == SEMANTIC_SPECS[0].inclusion


def test_corrections_keep_original_stats_and_add_after_counts():
    record = {
        "query_id": "SEM01",
        "silver_labels": [
            label("A", method="llm_annotation", evidence={"reason": "a"}),
            label("B", method="llm_annotation", evidence={"reason": "b"}),
        ],
        "annotation": {"assessed_cards": 2512, "positive": 2, "negative": 2510},
        "verification": {"status": "unverified"},
    }
    corrected = apply_corrections([record], {"SEM01": {"add": ["C"], "remove": ["A"]}})
    result = corrected[0]
    assert [item["card_code"] for item in result["silver_labels"]] == ["B", "C"]
    assert result["annotation"]["positive"] == 2
    assert result["annotation"]["negative"] == 2510
    assert result["annotation"]["corrections"] == {
        "added": 1,
        "removed": 1,
        "reviewed": 2,
        "positive_after": 2,
        "negative_after": 2510,
    }
    assert result["verification"]["status"] == "partial"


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
