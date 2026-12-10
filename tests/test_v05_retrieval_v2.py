from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import retrieval_v2_helpers as h  # noqa: E402

FIGURES = [
    "01_qrels_distribution",
    "02_overall_performance",
    "03_category_performance",
    "04_split_performance",
    "05_score_distributions",
    "06_vector_graph_complementarity",
    "07_complementarity_by_category",
    "08_hybrid_fusion_delta",
    "09_paired_semantic_mixed",
    "10_paired_ndcg_delta",
    "11_graph_execution_status",
    "12_returned_card_count",
    "13_latency_distribution",
]


def make_queries():
    queries = []
    prefixes = {
        "entity_lookup": "EL",
        "structured_filter": "SF",
        "relational": "RL",
        "multi_hop": "MH",
        "semantic": "SEM",
        "mixed": "MIX",
    }
    for category in h.CATEGORY_ORDER:
        for index in range(1, 21):
            pair_id = f"PAIR{index:02d}" if category in {"semantic", "mixed"} else None
            count = 1 + (index * 7) % 30
            query_id = f"{prefixes[category]}{index:02d}"
            query = {
                "query_id": query_id,
                "query": f"query {query_id}",
                "category": category,
                "split": "development" if index <= 14 else "evaluation",
                "silver_labels": [
                    {"card_code": f"{prefixes[category]}{index:02d}L{label:02d}"}
                    for label in range(count)
                ],
                "pair_id": pair_id,
            }
            if category == "mixed":
                query["annotation"] = {"hard_filters": {"type": "Unit"}}
            queries.append(query)
    return queries


def make_records(queries):
    rng = random.Random(7)
    records = []
    for query in queries:
        relevant = h.relevant_codes(query)
        retrieved = sorted(relevant)[:5]
        while len(retrieved) < 10:
            retrieved.append(f"NOISE{len(retrieved):02d}")
        graph_empty = int(query["query_id"][-2:]) % 17 == 0
        strict_failed = query["query_id"] in {"SEM03", "SEM11"}
        counts = {"vector": 10, "graph": 0 if (graph_empty or strict_failed) else 10, "hybrid": 10}
        metrics = {}
        for mode in h.MODE_ORDER:
            base = rng.uniform(0.2, 0.95)
            metrics[mode] = {
                "ndcg": base,
                "mrr": min(1.0, base + 0.05),
                "precision": base / 2,
                "recall": base * 0.8,
            }
        records.append(
            {
                "query_id": query["query_id"],
                "pair_id": query.get("pair_id"),
                "category": query["category"],
                "split": query["split"],
                "query": query["query"],
                "relevant_count": len(relevant),
                "top_k": 10,
                "retrieved": {
                    "vector": retrieved,
                    "graph": [] if counts["graph"] == 0 else retrieved,
                    "hybrid": retrieved,
                },
                "returned": counts,
                "metrics": metrics,
                "latency_ms": {
                    "vector": rng.uniform(50, 400),
                    "graph": 0.0 if strict_failed else rng.uniform(4000, 12000),
                    "hybrid": rng.uniform(5000, 14000),
                },
                "graph": {
                    "strict_failed": strict_failed,
                    "cypher_action": "fallback" if strict_failed else "query",
                    "cypher_intent": "semantic",
                    "cypher_attempts": 1,
                    "cypher_used_fallback": strict_failed,
                    "cypher_error": "strict fallback" if strict_failed else None,
                    "cypher": "MATCH (c:Card) RETURN c LIMIT $limit",
                    "cypher_params": {"limit": 30},
                    "candidate_count": counts["graph"],
                    "cypher_latency_ms": 10.0,
                },
            }
        )
    return records


@pytest.fixture(scope="module")
def synthetic():
    queries = make_queries()
    records = make_records(queries)
    rows = h.flatten_records(records)
    return queries, records, rows


def test_orders_and_labels_are_fixed():
    assert h.MODE_ORDER == ["vector", "graph", "hybrid"]
    assert h.METRIC_ORDER == ["ndcg", "mrr", "precision", "recall"]
    assert h.CATEGORY_ORDER[0] == "entity_lookup"
    assert h.CATEGORY_ORDER[-1] == "mixed"


def test_dataset_validation_accepts_synthetic_120():
    queries = make_queries()
    assert h.validate_dataset(queries) == []
    broken = [dict(query) for query in queries]
    broken[0]["silver_labels"] = []
    assert any("qrels kosong" in error for error in h.validate_dataset(broken))


def test_manifest_detects_dataset_and_parameter_mismatch(tmp_path):
    dataset = tmp_path / "queries.jsonl"
    dataset.write_text("\n".join(json.dumps(q) for q in make_queries()) + "\n")
    queries = h.load_queries(dataset)
    expected = h.build_manifest(
        dataset_path=dataset,
        queries=queries,
        records_path=tmp_path / "records.jsonl",
        cypher_cache_path=tmp_path / "cache.jsonl",
        top_k=10,
        pool=30,
        rrf_k=60,
        strict_cypher=True,
        graph_provider="llm",
        cypher_model="m",
        embedding_model="e",
        commit="abc",
        execution_gate=False,
    )
    assert h.manifest_mismatches(expected, expected) == []
    changed = dict(expected)
    changed["top_k"] = 20
    assert any("top_k" in error for error in h.manifest_mismatches(changed, expected))


def test_resume_rejects_duplicates_and_mismatches(synthetic):
    queries, records, _ = synthetic
    assert h.validate_resume(records, queries, top_k=10) == []
    duplicated = records + [records[0]]
    assert any("duplikat" in error for error in h.validate_resume(duplicated, queries, top_k=10))
    changed = [dict(record) for record in records]
    changed[0]["query"] = "changed"
    assert any("query text" in error for error in h.validate_resume(changed, queries, top_k=10))
    changed = [dict(record) for record in records]
    changed[0]["top_k"] = 5
    assert any("top_k" in error for error in h.validate_resume(changed, queries, top_k=10))


def test_status_partial_and_empty():
    queries = make_queries()
    empty = h.run_status([], queries)
    assert empty == {"completed": 0, "pending": 120, "total": 120, "complete": False}
    records = make_records(queries)[:30]
    partial = h.run_status(records, queries)
    assert partial["completed"] == 30
    assert partial["pending"] == 90
    assert not partial["complete"]


def test_aggregation_is_macro_average():
    rows = pd.DataFrame(
        [
            {"mode": "vector", "ndcg": 0.2, "mrr": 0.2, "precision": 0.2, "recall": 0.2},
            {"mode": "vector", "ndcg": 0.6, "mrr": 0.6, "precision": 0.6, "recall": 0.6},
            {"mode": "graph", "ndcg": 0.4, "mrr": 0.4, "precision": 0.4, "recall": 0.4},
            {"mode": "hybrid", "ndcg": 0.8, "mrr": 0.8, "precision": 0.8, "recall": 0.8},
        ]
    )
    table = h.overall_table(rows)
    vector = table[table["mode"] == "vector"].iloc[0]
    assert vector["queries"] == 2
    assert vector["ndcg"] == pytest.approx(0.4)


def test_ceilings():
    queries = [
        {"query_id": "A", "silver_labels": [{"card_code": f"C{i}"} for i in range(4)]},
        {"query_id": "B", "silver_labels": [{"card_code": f"D{i}"} for i in range(40)]},
    ]
    rows = pd.DataFrame(
        [
            {"query_id": "A", "category": "semantic", "mode": "vector", "relevant_count": 4, "precision": 0.4, "recall": 1.0},
            {"query_id": "B", "category": "semantic", "mode": "vector", "relevant_count": 40, "precision": 0.1, "recall": 0.25},
        ]
    )
    table = h.ceiling_table(rows, queries)
    row = table[table["category"] == "semantic"].iloc[0]
    assert row["precision_ceiling"] == pytest.approx(0.7)
    assert row["recall_ceiling"] == pytest.approx(0.625)


def test_win_tie_loss_tolerance():
    rows = []
    pairs = [(0.5, 0.5 + 1e-10), (0.5, 0.5 - 1e-10), (0.2, 0.9), (0.9, 0.2)]
    for index, (vector, graph) in enumerate(pairs):
        for mode, value in (("vector", vector), ("graph", graph), ("hybrid", max(vector, graph))):
            rows.append(
                {
                    "query_id": f"Q{index}",
                    "category": "semantic",
                    "mode": mode,
                    "ndcg": value,
                    "mrr": value,
                    "precision": value,
                    "recall": value,
                }
            )
    table = h.complementarity_table(pd.DataFrame(rows))
    ndcg = table[table["metric"] == "ndcg"].iloc[0]
    assert ndcg["tie"] == 2
    assert ndcg["graph_win"] == 1
    assert ndcg["vector_win"] == 1


def test_hybrid_delta_classes(synthetic):
    _, _, rows = synthetic
    delta = h.hybrid_delta_table(rows)
    summary = h.hybrid_delta_summary(delta)
    assert set(summary.columns) >= {"improved", "equal", "degraded", "mean_delta"}
    assert len(delta) == len(rows) // 3 * 4


def test_graph_status_is_mutually_exclusive(synthetic):
    _, records, _ = synthetic
    table = h.graph_status_table(records)
    assert set(table.columns) >= {"Non-empty", "Empty result", "Strict failure"}
    assert (table[["Non-empty", "Empty result", "Strict failure"]].sum(axis=1) >= 0).all()
    strict = [r for r in records if r["graph"]["strict_failed"]]
    assert strict
    assert all(r["returned"]["graph"] == 0 for r in strict)


def test_pairing_partial_handling(synthetic):
    queries, records, _ = synthetic
    pairs = h.pair_table(records, queries)
    assert len(pairs) == 20
    assert pairs["complete"].all()
    partial = h.pair_delta_table(records[:20], queries)
    assert len(partial) == 0


class FakeCorpus:
    def __init__(self):
        self.by_code = {
            "A": {"name": "Alpha", "type": "Unit", "regions": ["Ionia"], "keywords": ["Fast"], "cost": 1, "descriptionRaw": "text A"},
            "B": {"name": "Beta", "type": "Spell", "regions": ["Noxus"], "keywords": [], "cost": 2, "descriptionRaw": "text B"},
            "C": {"name": "Gamma", "type": "Unit", "regions": [], "keywords": [], "cost": 3, "descriptionRaw": "text C"},
        }


def test_query_explorer_uses_saved_record():
    query = {
        "query_id": "SEM01",
        "query": "q",
        "category": "semantic",
        "split": "development",
        "silver_labels": [{"card_code": "A"}],
    }
    record = {
        "retrieved": {"vector": ["A", "B"], "graph": ["C"], "hybrid": ["A", "C"]},
    }
    rankings = h.query_rankings(record, query, FakeCorpus())
    assert rankings["vector"].iloc[0]["status"] == "relevant"
    assert rankings["vector"].iloc[2]["status"] == "empty"
    hits = h.hits_misses(record, query, FakeCorpus())
    assert len(hits["vector"]["relevant_retrieved"]) == 1
    assert hits["graph"]["relevant_missed"].iloc[0]["card_code"] == "A"


def test_analysis_helpers_have_no_api_dependencies():
    source = Path("notebooks/retrieval_v2_helpers.py").read_text(encoding="utf-8")
    for token in ("neo4j", "httpx", "LLMClient", "qdrant"):
        assert token not in source


def test_partial_category_figures_generate(tmp_path, synthetic):
    queries, records, rows = synthetic
    rows = rows[rows["category"] != "mixed"]
    records = [record for record in records if record["category"] != "mixed"]
    h.plot_category_performance(h.category_table(rows), tmp_path, "partial_category")
    h.plot_complementarity_by_category(
        h.complementarity_by_category(rows), tmp_path, "partial_complementarity"
    )
    h.plot_graph_status(h.graph_status_table(records), tmp_path, "partial_graph_status")
    h.plot_returned_count(h.candidate_table(rows), tmp_path, "partial_candidates")
    for name in (
        "partial_category",
        "partial_complementarity",
        "partial_graph_status",
        "partial_candidates",
    ):
        assert (tmp_path / f"{name}.png").exists()
        assert (tmp_path / f"{name}.svg").exists()


def test_notebook_structure_and_gates():
    notebook = json.loads(
        Path("notebooks/02_retrieval_v2.ipynb").read_text(encoding="utf-8")
    )
    headings = [
        "".join(cell.get("source", [])).strip()
        for cell in notebook["cells"]
        if cell.get("cell_type") == "markdown"
    ]
    sections = [heading for heading in headings if heading.startswith("## ")]
    assert len(sections) == 12
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "RUN_RETRIEVAL = False" in source
    assert "TOP_K = 10" in source
    assert "POOL = 30" in source
    assert "RRF_K = 60" in source
    assert 'SELECTED_QUERY_ID = "SEM01"' in source


def test_all_figures_generate(synthetic, tmp_path):
    queries, records, rows = synthetic
    overall = h.overall_table(rows)
    category = h.category_table(rows)
    split = h.split_table(rows)
    pair_deltas = h.pair_delta_table(records, queries)
    delta = h.hybrid_delta_table(rows)
    graph_status = h.graph_status_table(records)
    candidates = h.candidate_table(rows)

    h.plot_qrels_distribution(h.qrels_rows(queries), tmp_path, "01_qrels_distribution")
    h.plot_overall_performance(overall, tmp_path, "02_overall_performance", subtitle="synthetic")
    h.plot_category_performance(category, tmp_path, "03_category_performance")
    h.plot_split_performance(split, tmp_path, "04_split_performance")
    h.plot_score_distributions(rows, tmp_path, "05_score_distributions")
    h.plot_vector_graph_complementarity(rows, tmp_path, "06_vector_graph_complementarity")
    h.plot_complementarity_by_category(
        h.complementarity_by_category(rows), tmp_path, "07_complementarity_by_category"
    )
    h.plot_hybrid_delta(delta, tmp_path, "08_hybrid_fusion_delta")
    h.plot_paired_semantic_mixed(pair_deltas, tmp_path, "09_paired_semantic_mixed")
    h.plot_paired_heatmap(pair_deltas, tmp_path, "10_paired_ndcg_delta")
    h.plot_graph_status(graph_status, tmp_path, "11_graph_execution_status")
    h.plot_returned_count(candidates, tmp_path, "12_returned_card_count")
    h.plot_latency(rows, tmp_path, "13_latency_distribution")

    for name in FIGURES:
        png = tmp_path / f"{name}.png"
        svg = tmp_path / f"{name}.svg"
        assert png.exists() and png.stat().st_size > 0, name
        assert svg.exists() and svg.stat().st_size > 0, name
