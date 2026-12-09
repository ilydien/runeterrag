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
import time
from collections import Counter, defaultdict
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


def rrf_fuse(ranked_lists: list[list[str]], *, k: int = 60) -> list[str]:
    """Gabungkan daftar peringkat dengan Reciprocal Rank Fusion.

    Duplikat di dalam satu daftar dihitung sekali agar satu retriever tidak
    memberi bobot ganda pada kartu yang sama.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        seen: set[str] = set()
        for rank, code in enumerate(ranked, start=1):
            if not code or code in seen:
                continue
            seen.add(code)
            scores[code] += 1.0 / (k + rank)
    return [code for code, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))]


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


class Retriever:
    """Tiga mode retrieval di atas satu driver Neo4j dan satu client Qdrant."""

    def __init__(
        self,
        *,
        driver: Any,
        qdrant: Any,
        provider: Any,
        top_k: int = 10,
        pool: int = 30,
        rrf_k: int = 60,
        strict_cypher: bool = True,
    ) -> None:
        self.driver = driver
        self.qdrant = qdrant
        self.provider = provider
        self.top_k = int(top_k)
        self.pool = int(pool)
        self.rrf_k = int(rrf_k)
        self.strict_cypher = bool(strict_cypher)

    def graph_candidates(self, text: str) -> tuple[list[str], dict[str, Any]]:
        started = time.perf_counter()
        result = self.provider.search(self.driver, text, {}, limit=self.pool)
        codes = [code for code in (card_code(card) for card in result.cards) if code]
        strict_failed = bool(self.strict_cypher and result.used_fallback)
        if strict_failed:
            codes = []
        meta = result.meta()
        meta.update(
            {
                "strict_failed": strict_failed,
                "candidate_count": len(codes),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            }
        )
        return codes[: self.pool], meta

    def vector_candidates(self, text: str) -> list[str]:
        from src.vector.search import vector_search

        rows = vector_search(text, filters=None, top_k=self.pool, client=self.qdrant)
        codes = [code for code in (card_code(row) for row in rows) if code]
        return codes[: self.pool]

    def run(
        self, query: dict[str, Any]
    ) -> tuple[dict[str, list[str]], dict[str, float], dict[str, Any]]:
        graph, graph_meta = self.graph_candidates(str(query["query"]))

        started = time.perf_counter()
        vector = self.vector_candidates(str(query["query"]))
        vector_ms = round((time.perf_counter() - started) * 1000, 3)

        started = time.perf_counter()
        hybrid = rrf_fuse([graph, vector], k=self.rrf_k)[: self.top_k]
        fusion_ms = round((time.perf_counter() - started) * 1000, 3)

        ranked = {
            "vector": vector[: self.top_k],
            "graph": graph[: self.top_k],
            "hybrid": hybrid,
        }
        latency = {
            "vector": vector_ms,
            "graph": float(graph_meta["elapsed_ms"]),
            "hybrid": round(float(graph_meta["elapsed_ms"]) + vector_ms + fusion_ms, 3),
        }
        return ranked, latency, graph_meta
