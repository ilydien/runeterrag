from __future__ import annotations

import json

from benchmarks.v04 import report_low_scores as report


def test_classify_group_separates_refusal_fallback_normal():
    assert report.classify_group("Bukti tidak cukup.", True) == "refusal"
    assert (
        report.classify_group("Konteks tidak mencantumkan informasi rarity.", True)
        == "refusal"
    )
    assert report.classify_group("Kartu yang relevan: ...", False) == "fallback"
    assert report.classify_group("Jawaban normal.", True) == "normal"


def test_load_report_rows_merges_generation_metadata(tmp_path):
    results = {
        "summary": {"faithfulness": {"mean": 0.5}},
        "scores": [
            {
                "query_id": "Q1",
                "category": "entity_lookup",
                "split": "evaluation",
                "user_input": "Q?",
                "response": "Bukti tidak cukup.",
                "retrieved_contexts": ["ctx"],
                "faithfulness": 1.0,
                "answer_relevancy": 0.0,
            }
        ],
    }
    generation = {
        "query_id": "Q1",
        "question": "Q?",
        "answer": "Bukti tidak cukup.",
        "llm_used": True,
        "citations": [],
        "card_codes": ["01IO001"],
    }
    results_path = tmp_path / "results.json"
    generation_path = tmp_path / "generation.jsonl"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    generation_path.write_text(json.dumps(generation) + "\n", encoding="utf-8")

    rows, summary = report.load_report_rows(results_path, generation_path)

    assert summary["faithfulness"]["mean"] == 0.5
    assert len(rows) == 1
    assert rows[0]["group"] == "refusal"
    assert rows[0]["card_codes"] == ["01IO001"]
    assert rows[0]["contexts"] == ["ctx"]


def test_worst_score_uses_lowest_metric():
    assert report.worst_score({"faithfulness": 0.9, "answer_relevancy": 0.2}) == 0.2
    assert report.worst_score({"faithfulness": 0.4, "answer_relevancy": 0.8}) == 0.4
    assert report.worst_score({"faithfulness": None, "answer_relevancy": 0.3}) == 0.3
