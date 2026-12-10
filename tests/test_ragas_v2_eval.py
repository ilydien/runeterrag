from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.v04 import ragas_eval_v2 as ev
from src.generation.context import (
    CONTEXT_SCHEMA_VERSION,
    context_hash,
    serialize_contexts,
)


def _generation_row() -> dict:
    cards = [
        {"cardCode": "01SI000", "name": "Card 0", "type": "Unit"},
        {"cardCode": "01SI001", "name": "Card 1", "type": "Spell"},
    ]
    contexts = serialize_contexts(cards)
    return {
        "query_id": "Q1",
        "category": "structured_filter",
        "split": "evaluation",
        "question": "Q?",
        "answer": "Card 0 (01SI000).",
        "retrieved_card_codes": ["01SI000", "01SI001"],
        "generation_card_codes": ["01SI000", "01SI001"],
        "generation_contexts": contexts,
        "generation_messages": [{"attempt": 1, "messages": [], "status": "success"}],
        "context_count": 2,
        "context_hash": context_hash(contexts),
        "context_schema_version": CONTEXT_SCHEMA_VERSION,
        "generation_prompt_version": "v5",
        "response_status": "normal",
    }


def test_default_output_is_v05_v2_namespace():
    assert "queries_v0.5" in str(ev.DEFAULT_QUERIES)
    assert "v05" in str(ev.DEFAULT_INPUT)
    assert "v05" in str(ev.DEFAULT_ROOT)
    assert ev.DEFAULT_DATASET_VERSION == "v0.5"


def test_valid_exact_generation_context_passes():
    ev.validate_generation_row(_generation_row())


def test_context_hash_mismatch_is_rejected():
    row = _generation_row()
    row["context_hash"] = "bad"
    with pytest.raises(SystemExit, match="context_hash"):
        ev.validate_generation_row(row)


def test_legacy_generation_is_not_reconstructed(tmp_path):
    path = tmp_path / "generation.jsonl"
    path.write_text(
        json.dumps(
            {
                "query_id": "Q1",
                "question": "Q?",
                "answer": "A.",
                "contexts": ["ctx"],
                "card_codes": ["01SI000"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="legacy"):
        ev.load_generation(path)


def test_cache_namespace_changes_when_contract_changes():
    first = ev.cache_config()
    second = dict(first)
    second["statement_prompt_version"] = "different"
    assert ev.cache_namespace(first) != ev.cache_namespace(second)


def test_manifest_records_v05_dataset(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    ev.write_manifest(
        manifest_path,
        input_path=tmp_path / "generation.jsonl",
        root=tmp_path,
        cache_path=tmp_path / "cache" / "abc",
        config_payload=ev.cache_config(),
        n=120,
        dataset_path=ev.DEFAULT_QUERIES,
        dataset_version=ev.DEFAULT_DATASET_VERSION,
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["dataset_version"] == "v0.5"
    assert manifest["dataset_path"].endswith("queries_v0.5.jsonl")
    assert manifest["dataset_hash"]
