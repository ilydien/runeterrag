from __future__ import annotations

import pytest

from benchmarks.v04.retrieval import (
    Retriever,
    evaluate_query,
    graph_diagnostics,
    flatten_records,
    rrf_fuse,
    recall_cap,
    score_retrieved,
    validate_queries,
)


def make_query(query_id: str, category: str, labels: list[str], **extra):
    record = {
        "query_id": query_id,
        "category": category,
        "split": "development",
        "query": f"query {query_id}",
        "answerable": True,
        "silver_labels": [{"card_code": code} for code in labels],
    }
    record.update(extra)
    return record


def test_rrf_fuse_prefers_agreement_and_is_deterministic():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused[:2] == ["a", "b"]
    assert fused[2:] == ["c", "d"]


def test_rrf_fuse_ignores_duplicates_inside_one_list():
    fused = rrf_fuse([["a", "a", "b"]], k=60)
    assert fused == ["a", "b"]


def test_score_retrieved_perfect_list():
    metrics = score_retrieved(["a", "b"], {"a", "b"}, top_k=10)
    assert metrics["ndcg"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == pytest.approx(0.2)


def test_score_retrieved_respects_top_k():
    metrics = score_retrieved(["x", "y", "a"], {"a"}, top_k=2)
    assert metrics["mrr"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["ndcg"] == 0.0


def test_recall_cap_uses_label_count():
    assert recall_cap(4, top_k=10) == 1.0
    assert recall_cap(40, top_k=10) == pytest.approx(0.25)
    assert recall_cap(0, top_k=10) == 0.0


def test_evaluate_query_slices_each_mode_to_top_k():
    query = make_query("Q1", "semantic", ["a", "b", "c"])
    ranked = {
        "vector": ["a", "x", "y", "z"],
        "graph": ["c", "a"],
        "hybrid": ["a", "c"],
    }
    record = evaluate_query(
        query,
        ranked,
        top_k=2,
        latency_ms={"vector": 1.0, "graph": 2.0, "hybrid": 3.0},
        graph_meta={"cypher_action": "query"},
    )
    assert record["retrieved"]["vector"] == ["a", "x"]
    assert record["returned"]["graph"] == 2
    assert record["metrics"]["graph"]["recall"] == pytest.approx(2 / 3)
    assert record["recall_cap"] == pytest.approx(2 / 3)
    assert record["graph"]["cypher_action"] == "query"


def test_validate_queries_reports_short_category_and_filter_leak():
    queries = [
        make_query("Q1", "semantic", ["a"]),
        make_query("Q2", "semantic", []),
        make_query("Q3", "mixed", ["b"], filters={"region": "Ionia"}),
    ]
    problems = validate_queries(
        queries, per_category=1, expected_total=3
    )
    assert any("label relevan kosong" in problem for problem in problems)
    assert any("field terlarang filters" in problem for problem in problems)


def test_validate_queries_accepts_clean_input():
    queries = [make_query("Q1", "semantic", ["a"])]
    assert validate_queries(queries, per_category=1, expected_total=1) == []


class FakeProvider:
    def __init__(self, codes, *, used_fallback=False, action="query"):
        self.codes = codes
        self.used_fallback = used_fallback
        self.action = action

    def search(self, driver, query, filters=None, *, limit=30):
        class Result:
            def __init__(self, codes, used_fallback, action):
                self.cards = [{"cardCode": code} for code in codes]
                self.used_fallback = used_fallback
                self.action = action

            def meta(self):
                return {
                    "cypher_action": self.action,
                    "cypher_used_fallback": self.used_fallback,
                    "cypher_latency_ms": 1.0,
                    "cypher_attempts": 1,
                }

        return Result(self.codes[:limit], self.used_fallback, self.action)


def test_strict_cypher_drops_regex_fallback():
    retriever = Retriever(
        driver=object(),
        qdrant=object(),
        provider=FakeProvider(["a", "b"], used_fallback=True),
        strict_cypher=True,
    )
    codes, meta = retriever.graph_candidates("query")
    assert codes == []
    assert meta["strict_failed"] is True


def test_graph_candidates_keep_provider_order():
    retriever = Retriever(
        driver=object(),
        qdrant=object(),
        provider=FakeProvider(["b", "a"]),
        strict_cypher=True,
    )
    codes, meta = retriever.graph_candidates("query")
    assert codes == ["b", "a"]
    assert meta["strict_failed"] is False


def test_flatten_and_diagnostics_shapes():
    query = make_query("Q1", "semantic", ["a"])
    ranked = {"vector": ["a"], "graph": [], "hybrid": ["a"]}
    record = evaluate_query(
        query,
        ranked,
        top_k=10,
        graph_meta={"cypher_action": "query", "cypher_used_fallback": False},
    )
    rows = flatten_records([record])
    assert [row["mode"] for row in rows] == ["vector", "graph", "hybrid"]
    diag = graph_diagnostics([record])
    assert diag[0]["empty_graph"] is True
    assert diag[0]["action"] == "query"
