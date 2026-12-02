from __future__ import annotations

from benchmarks.metrics import (
    evidence_completeness,
    evidence_precision,
    evidence_recall,
    mrr,
    ndcg_at_k,
    precision_at_k,
    precision_returned,
    recall_at_k,
)


def test_retrieval_metrics_basic() -> None:
    retrieved = ["A", "B", "C", "D"]
    relevant = {"B", "D"}
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert precision_at_k(retrieved, relevant, 3) == 1 / 3
    assert precision_returned(retrieved, relevant, 3) == 1 / 3
    assert mrr(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, 3) < 1.0


def test_metrics_with_no_hits() -> None:
    assert recall_at_k(["A"], {"B"}, 10) == 0.0
    assert precision_at_k(["A"], {"B"}, 10) == 0.0
    assert precision_returned(["A"], {"B"}, 10) == 0.0
    assert mrr(["A"], {"B"}) == 0.0
    assert ndcg_at_k(["A"], {"B"}, 10) == 0.0


def test_precision_at_k_is_not_inflated_by_short_lists() -> None:
    # Satu hasil yang tepat tidak boleh memberi P@10 = 1.0.
    assert precision_at_k(["A"], {"A"}, 10) == 0.1
    assert precision_returned(["A"], {"A"}, 10) == 1.0


def test_evidence_metrics() -> None:
    required = {"A", "B", "C"}
    context = ["A", "B", "X", "Y"]
    assert evidence_recall(context, required) == 2 / 3
    assert evidence_precision(context, required) == 0.5
    assert evidence_completeness(context, required) == 0.0
    assert evidence_completeness(["A", "B", "C"], required) == 1.0


def test_evidence_metrics_without_requirement() -> None:
    assert evidence_recall(["A"], set()) == 1.0
    assert evidence_completeness(["A"], set()) == 1.0
    assert evidence_precision(["A"], set()) == 0.0
    assert evidence_precision([], {"A"}) == 0.0
