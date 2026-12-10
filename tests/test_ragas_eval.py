from __future__ import annotations

import pandas as pd

from benchmarks.v04 import ragas_eval
from benchmarks.v04.embeddings import E5QueryEmbeddings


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


class _Vectors(list):
    def tolist(self):
        return [list(vector) for vector in self]


class _FakeEmbeddingModel:
    device = "cuda:0"

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return _Vectors([[1.0, 0.0] for _ in texts])

    def get_sentence_embedding_dimension(self):
        return 2


def test_e5_embeddings_use_query_prefix_and_gpu_contract():
    embedder = E5QueryEmbeddings("fake/e5", device="cuda:0", batch_size=4)
    fake = _FakeEmbeddingModel()
    embedder._model = fake

    vector = embedder.embed_query("siapa Karma?")
    documents = embedder.embed_documents(["pertanyaan turunan"])

    assert vector == [1.0, 0.0]
    assert documents == [[1.0, 0.0]]
    assert fake.calls[0][0] == ["query: siapa Karma?"]
    assert fake.calls[1][0] == ["query: pertanyaan turunan"]
    assert fake.calls[0][1]["normalize_embeddings"] is True
    assert fake.calls[0][1]["batch_size"] == 4
    assert embedder.resolved_device == "cuda:0"
    assert embedder.embedding_dimension == 2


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
