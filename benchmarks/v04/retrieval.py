"""Runner evaluasi retrieval v0.4.

Tiga mode yang diuji:

    vector   vector-only, tanpa filter
    graph    text-to-Cypher saja, tanpa fallback regex
    hybrid   RRF paralel vector + graph, dua daftar kandidat independen

Qrels dibaca dari ``benchmarks/queries_v0.4.jsonl``. Semua label silver dipakai
apa adanya; modul ini tidak menyaring label.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k

MODES = ("vector", "graph", "hybrid")
METRIC_KEYS = ("ndcg", "mrr", "precision", "recall")
FORBIDDEN_FIELDS = ("filters", "reference_filters", "required_evidence")


def load_queries(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def card_code(item: dict[str, Any]) -> str:
    return str(item.get("card_code") or item.get("cardCode") or "")


def relevant_codes(query: dict[str, Any]) -> set[str]:
    return {
        str(label["card_code"])
        for label in query.get("silver_labels") or []
        if label.get("card_code") and int(label.get("relevance", 1)) > 0
    }


def validate_queries(
    queries: list[dict[str, Any]],
    *,
    per_category: int = 20,
    expected_total: int = 120,
) -> list[str]:
    """Kembalikan daftar masalah; list kosong berarti qrels siap dievaluasi."""
    problems: list[str] = []
    if len(queries) != expected_total:
        problems.append(f"jumlah query {len(queries)}, seharusnya {expected_total}")

    counts = Counter(str(query.get("category")) for query in queries)
    for category, count in sorted(counts.items()):
        if count != per_category:
            problems.append(f"{category}: {count} query, seharusnya {per_category}")

    for query in queries:
        query_id = query.get("query_id", "?")
        if not relevant_codes(query):
            problems.append(f"{query_id}: label relevan kosong")
        for field in FORBIDDEN_FIELDS:
            if field in query:
                problems.append(f"{query_id}: field terlarang {field}")
        if not str(query.get("query") or "").strip():
            problems.append(f"{query_id}: teks query kosong")
    return problems


def score_retrieved(
    retrieved: list[str],
    relevant: set[str],
    *,
    top_k: int,
) -> dict[str, float]:
    items = list(retrieved)[:top_k]
    return {
        "ndcg": ndcg_at_k(items, relevant, top_k),
        "mrr": mrr(items, relevant),
        "precision": precision_at_k(items, relevant, top_k),
        "recall": recall_at_k(items, relevant, top_k),
    }


def recall_cap(relevant_count: int, *, top_k: int) -> float:
    """Batas atas recall@k: k/|R| bila label lebih banyak dari k."""
    if relevant_count <= 0:
        return 0.0
    return min(1.0, top_k / relevant_count)


def evaluate_query(
    query: dict[str, Any],
    ranked: dict[str, list[str]],
    *,
    top_k: int,
    latency_ms: dict[str, float] | None = None,
    graph_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    relevant = relevant_codes(query)
    record: dict[str, Any] = {
        "query_id": query["query_id"],
        "category": query.get("category"),
        "split": query.get("split"),
        "query": query.get("query"),
        "top_k": top_k,
        "relevant_count": len(relevant),
        "recall_cap": recall_cap(len(relevant), top_k=top_k),
        "retrieved": {},
        "returned": {},
        "metrics": {},
        "latency_ms": {},
        "graph": graph_meta or {},
    }
    for mode in MODES:
        codes = list(ranked.get(mode) or [])[:top_k]
        record["retrieved"][mode] = codes
        record["returned"][mode] = len(codes)
        record["metrics"][mode] = score_retrieved(codes, relevant, top_k=top_k)
        record["latency_ms"][mode] = float((latency_ms or {}).get(mode, 0.0))
    return record


def flatten_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ubah satu record per query menjadi satu baris per mode."""
    rows: list[dict[str, Any]] = []
    for record in records:
        for mode in MODES:
            metrics = record["metrics"][mode]
            rows.append(
                {
                    "mode": mode,
                    "query_id": record["query_id"],
                    "category": record["category"],
                    "split": record["split"],
                    "relevant_count": record["relevant_count"],
                    "recall_cap": record["recall_cap"],
                    "returned": record["returned"][mode],
                    "latency_ms": record["latency_ms"][mode],
                    **metrics,
                }
            )
    return rows


def graph_diagnostics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        meta = record.get("graph") or {}
        rows.append(
            {
                "query_id": record["query_id"],
                "category": record["category"],
                "action": meta.get("cypher_action"),
                "intent": meta.get("cypher_intent"),
                "attempts": meta.get("cypher_attempts"),
                "used_fallback": bool(meta.get("cypher_used_fallback")),
                "strict_failed": bool(meta.get("strict_failed")),
                "graph_returned": record["returned"]["graph"],
                "empty_graph": record["returned"]["graph"] == 0,
                "cypher_latency_ms": meta.get("cypher_latency_ms"),
                "error": meta.get("cypher_error") or "",
            }
        )
    return rows


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


from src.retrieval.evaluated import EvaluatedRetriever, rrf_fuse

Retriever = EvaluatedRetriever
