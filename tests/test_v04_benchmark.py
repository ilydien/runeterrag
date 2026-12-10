from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.v04.annotate import RULE_CATEGORIES, _validate_rows, annotate_llm, rule_labels
from benchmarks.v04.build import export, records_to_specs
from benchmarks.v04.corpus import load_corpus
from benchmarks.v04.generate import draft_records, paraphrase_specs
from benchmarks.v04.llm import Checkpoint, LLMClient, extract_json
from benchmarks.v04.schema import CATEGORIES, label, validate_dataset, validate_record
from benchmarks.v04.specs import QuerySpec, build_specs
from benchmarks.v04.verify import apply_corrections


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture(scope="module")
def specs(corpus):
    return build_specs(corpus)


def test_specs_have_20_per_category(specs):
    counts = Counter(spec.category for spec in specs)
    assert dict(counts) == {category: 20 for category in CATEGORIES}


def test_rule_specs_have_labels_and_match_independent_annotation(corpus, specs):
    for spec in specs:
        if spec.category not in RULE_CATEGORIES:
            continue
        expected = {item["card_code"] for item in spec.labels}
        recomputed = {item["card_code"] for item in rule_labels(spec, corpus)}
        assert expected
        assert expected == recomputed, spec.spec_id


def test_draft_has_no_reference_filters_at_top_level(corpus, specs):
    records = draft_records(specs, LLMClient())
    assert len(records) == 120
    for record in records:
        assert "filters" not in record
        assert "reference_filters" not in record
        assert "required_evidence" not in record
        assert record["relevance_criteria"]
        assert record["answerable"] is True


def test_validate_record_rejects_filter_leak(corpus, specs):
    record = next(record for record in draft_records(specs, LLMClient()) if record["category"] == "structured_filter")
    record["filters"] = {"region": "Ionia"}
    errors = validate_record(record, corpus)
    assert any("field terlarang" in error for error in errors)


def test_validate_dataset_counts(corpus, specs):
    records = draft_records(specs, LLMClient())
    errors, _ = validate_dataset(records, corpus)
    assert errors
    assert any("silver_labels" in error for error in errors)


def test_extract_json_handles_fence():
    payload = extract_json("```json\n[{\"ok\": true}]\n```")
    assert payload == [{"ok": True}]


def test_checkpoint_roundtrip(tmp_path):
    checkpoint = Checkpoint(tmp_path)
    assert checkpoint.load("stage", "key") is None
    checkpoint.save("stage", "key", {"value": 1})
    assert checkpoint.load("stage", "key") == {"value": 1}


def test_validate_rows_requires_every_card():
    with pytest.raises(ValueError, match="belum dinilai"):
        _validate_rows(
            [{"card_code": "A", "relevant": True, "reason": "ok"}],
            ["A", "B"],
        )


def test_apply_corrections_marks_verified():
    records = [
        {
            "query_id": "Q1",
            "silver_labels": [label("A", method="deterministic_rule")],
            "verification": {"status": "unverified", "reviewer": None, "notes": []},
        }
    ]
    apply_corrections(
        records,
        [{"query_id": "Q1", "add_codes": ["B"], "remove_codes": ["A"]}],
        reviewer="tester",
        note="checked",
    )
    assert [item["card_code"] for item in records[0]["silver_labels"]] == ["B"]
    assert records[0]["verification"]["status"] == "verified"
    assert records[0]["silver_labels"][0]["annotation_method"] == "human_correction"


def test_records_to_specs_roundtrip(corpus, specs):
    records = draft_records(specs, LLMClient())
    restored = records_to_specs(records)
    source = {(spec.spec_id, spec.category): spec for spec in specs}
    for spec in restored:
        original = source[(spec.spec_id, spec.category)]
        assert spec.query == original.query
        assert spec.relevance_criteria == original.relevance_criteria
        assert {x["card_code"] for x in spec.labels} == {x["card_code"] for x in original.labels}


def test_export_full_dataset(corpus, specs, tmp_path):
    records = draft_records(specs, LLMClient())
    code = next(iter(corpus.by_code))
    for record in records:
        if record["category"] in {"semantic", "mixed"}:
            record["silver_labels"] = [label(code, method="llm_annotation")]
            record["query_status"] = "annotated"
    path, errors, warnings = export(records, corpus=corpus, output=tmp_path / "v04.jsonl")
    assert path.exists()
    assert not errors
    data = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(data) == 120
    assert all("filters" not in row for row in data)


def test_annotation_batches_run_concurrently(monkeypatch, corpus, tmp_path):
    import threading

    from benchmarks.v04 import annotate as annotate_module

    barrier = threading.Barrier(2)
    lock = threading.Lock()
    active = {"now": 0, "max": 0}

    def fake_annotate_batch(spec, cards, client, checkpoint, *, batch_index):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        barrier.wait(timeout=2)
        rows = [
            {
                "card_code": card["cardCode"],
                "relevant": batch_index == 0 and index == 0,
                "reason": "test judgement",
            }
            for index, card in enumerate(cards)
        ]
        with lock:
            active["now"] -= 1
        return rows

    monkeypatch.setattr(annotate_module, "_annotate_batch", fake_annotate_batch)
    spec = QuerySpec(
        spec_id="SEM_TEST",
        category="semantic",
        query="efek test",
        relevance_criteria="kartu melakukan efek test",
        annotation_method="llm_annotation",
        semantic_criterion="efek test",
    )
    labels, stats = annotate_llm(
        spec,
        corpus,
        object(),
        Checkpoint(tmp_path),
        batch_size=1256,
        max_workers=2,
    )
    assert active["max"] == 2
    assert len(labels) == 1
    assert stats["assessed_cards"] == len(corpus.cards)


def test_llm_client_retries_transient_rate_limit(monkeypatch):
    from benchmarks.v04.llm import LLMClient, LLMRetryableError

    client = LLMClient(api_key="test", model="test-model", max_retries=2)
    calls = {"n": 0}

    def fake_chat(messages, *, max_tokens=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LLMRetryableError("HTTP 429")
        return '[{"ok": true}]'

    monkeypatch.setattr(client, "chat", fake_chat)
    monkeypatch.setattr("benchmarks.v04.llm.time.sleep", lambda _delay: None)
    result = client.chat_json(
        [{"role": "user", "content": "test"}],
        lambda payload: payload,
        stage="unit-test",
    )
    assert result == [{"ok": True}]
    assert calls["n"] == 2
