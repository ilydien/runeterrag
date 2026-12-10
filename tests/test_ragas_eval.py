from __future__ import annotations

import pandas as pd

from benchmarks.v04 import ragas_eval


def test_build_rows_keeps_metadata_aligned():
    records = [
        {
            "query_id": "Q1",
            "category": "entity_lookup",
            "split": "development",
            "question": "Q?",
            "answer": "A.",
            "contexts": ["ctx"],
        },
        {
            "query_id": "Q2",
            "category": "semantic",
            "split": "evaluation",
            "question": "",
            "answer": "A.",
            "contexts": [],
        },
    ]
    rows, meta = ragas_eval.build_rows(records)
    assert len(rows) == 1
    assert rows[0]["user_input"] == "Q?"
    assert meta[0]["query_id"] == "Q1"
    assert meta[0]["contexts_count"] == 1


def test_summary_handles_missing_metric():
    frame = pd.DataFrame(
        {
            "faithfulness": [1.0, 0.5],
            "answer_relevancy": [0.8, None],
        }
    )
    summary = ragas_eval.summary_from_frame(frame)
    assert summary["n"] == 2
    assert summary["faithfulness"]["mean"] == 0.75
    assert summary["answer_relevancy"]["valid"] == 1
    assert summary["answer_relevancy"]["missing"] == 1
