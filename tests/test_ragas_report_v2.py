from __future__ import annotations

import json

from benchmarks.v04 import report_low_scores_v2 as report


def test_report_v2_shows_valid_invalid_missing_and_trace(tmp_path):
    results = {
        "summary": {
            "faithfulness": {"mean": 0.2},
            "answer_relevancy": {"mean": 0.4},
        },
        "scores": [
            {
                "query_id": "Q1",
                "category": "entity_lookup",
                "split": "evaluation",
                "user_input": "Q1?",
                "response": "A1.",
                "retrieved_contexts": ["ctx"],
                "faithfulness": 0.2,
                "answer_relevancy": 0.4,
            },
            {
                "query_id": "Q2",
                "category": "mixed",
                "split": "development",
                "user_input": "Q2?",
                "response": "A2.",
                "retrieved_contexts": ["ctx"],
                "faithfulness": None,
                "answer_relevancy": None,
            },
        ],
    }
    generation = [
        {
            "query_id": "Q1",
            "question": "Q1?",
            "answer": "A1.",
            "generation_contexts": ["ctx"],
            "retrieved_card_codes": ["01SI001"],
            "generation_card_codes": ["01SI001"],
            "context_count": 1,
            "context_hash": "abc",
            "response_status": "normal",
            "llm_used": True,
        },
        {
            "query_id": "Q2",
            "question": "Q2?",
            "answer": "A2.",
            "generation_contexts": ["ctx"],
            "retrieved_card_codes": ["01SI002"],
            "generation_card_codes": ["01SI002"],
            "context_count": 1,
            "context_hash": "def",
            "response_status": "fallback",
            "llm_used": False,
        },
    ]
    traces = [
        {
            "query_id": "Q1",
            "metric": "faithfulness",
            "validation_status": "valid",
            "score": 0.2,
            "extracted_statements": ["S1"],
            "judgments": [{"i": 0, "statement": "S1", "verdict": 0, "reason": "no"}],
        },
        {
            "query_id": "Q1",
            "metric": "answer_relevancy",
            "validation_status": "valid",
            "score": 0.4,
            "generated_questions": [{"i": 0, "question": "Q?", "noncommittal": 0, "cosine": 0.4}],
        },
        {
            "query_id": "Q2",
            "metric": "faithfulness",
            "validation_status": "invalid",
            "validation_errors": ["bad"],
        },
    ]
    results_path = tmp_path / "results.json"
    generation_path = tmp_path / "generation.jsonl"
    traces_path = tmp_path / "traces.jsonl"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    generation_path.write_text(
        "\n".join(json.dumps(row) for row in generation) + "\n", encoding="utf-8"
    )
    traces_path.write_text(
        "\n".join(json.dumps(row) for row in traces) + "\n", encoding="utf-8"
    )
    rows, summary = report.load_rows(results_path, generation_path, traces_path)
    assert any(row["faithfulness_status"] == "invalid" for row in rows)
    assert any(row["answer_relevancy_status"] == "missing" for row in rows)
    html = report.render_report(
        rows,
        summary,
        f_threshold=0.7,
        r_threshold=0.7,
        results_path=results_path,
        generation_path=generation_path,
        traces_path=traces_path,
    )
    assert "Invalid metric" in html
    assert "Faithfulness trace" in html
    assert "Answer relevancy trace" in html
    assert "Q1" in html and "Q2" in html
    assert "context_hash" in html
