"""Runner benchmark retrieval RuneTerraG.

Mode:
    vector          vector-only
    graph           graph-only + graph relevance ranking
    hybrid          parallel graph + vector + RRF, tanpa expansion
    hybrid_expand   hybrid + post-fusion expansion 1 hop
    semantic_first  vector seeds -> graph related 1 hop
    all             jalankan semua mode di atas

Contoh:
    python -m benchmarks.run --mode all --top-k 10
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from neo4j import GraphDatabase

from benchmarks.metrics import (
    evidence_completeness,
    evidence_precision,
    evidence_recall,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    precision_returned,
    recall_at_k,
)
from src.common import config
from src.graph import queries
from src.retrieval.graph_provider import build_provider
from src.retrieval.hybrid import hybrid_search
from src.retrieval.router import intent_aware_search
from src.vector.load import get_client

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = ROOT / "benchmarks" / "queries.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "results" / "latest.json"

MODES = (
    "vector",
    "graph",
    "hybrid",
    "hybrid_expand",
    "hybrid_weighted",
    "semantic_first",
    "intent_aware",
)
logger = logging.getLogger(__name__)


def read_queries(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if limit is not None:
        rows = rows[: max(0, limit)]
    return rows


def codes_from_items(items: list[dict[str, Any]]) -> list[str]:
    return [
        str(item.get("card_code") or item.get("cardCode"))
        for item in items
        if item.get("card_code") or item.get("cardCode")
    ]


def graph_codes(
    driver,
    query: dict[str, Any],
    top_k: int,
    provider,
) -> list[str]:
    # Provider gold memakai filter oracle benchmark; regex/llm menerima query
    # mentah agar pendekatan konversi benar-benar diuji.
    filters = (query.get("filters") or {}) if provider.name == "gold" else {}
    result = provider.search(
        driver,
        query["query"],
        filters,
        limit=max(top_k * 5, 30),
    )
    return [
        str(card.get("cardCode") or "")
        for card in result.cards[:top_k]
        if card.get("cardCode")
    ]


def vector_codes(
    qdrant,
    query: dict[str, Any],
    top_k: int,
    filters: dict[str, Any] | None = None,
) -> list[str]:
    from src.vector.search import vector_search

    if filters is None:
        effective = query.get("filters") or None
    else:
        effective = filters or None
    rows = vector_search(
        query["query"],
        filters=effective,
        top_k=top_k,
        client=qdrant,
    )
    return codes_from_items(rows)[:top_k]


def weighted_rrf(
    ranked_lists: list[list[str]],
    weights: list[float],
    *,
    k: int = 60,
) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for rank, code in enumerate(ranked, start=1):
            scores[code] += weight / (k + rank)
    return [
        code
        for code, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]


def weighted_hybrid_codes(
    driver,
    qdrant,
    query: dict[str, Any],
    top_k: int,
    *,
    provider,
    graph_weight: float = 0.5,
) -> list[str]:
    graph_ranked = graph_codes(driver, query, max(top_k * 2, 20), provider)
    graph_filters = (
        provider.last_result.filters
        if provider.last_result is not None
        else (query.get("filters") or {})
    )
    vector_ranked = vector_codes(
        qdrant,
        query,
        max(top_k * 2, 20),
        filters=graph_filters,
    )
    return weighted_rrf(
        [graph_ranked, vector_ranked],
        [graph_weight, 1.0],
    )[:top_k]


def semantic_first_codes(driver, qdrant, query: dict[str, Any], top_k: int) -> list[str]:
    seeds = vector_codes(qdrant, query, top_k)
    ordered: list[str] = []
    seen: set[str] = set()
    for code in seeds:
        if code and code not in seen:
            seen.add(code)
            ordered.append(code)
        try:
            related = queries.related(
                driver,
                code,
                rel_types=["ASSOCIATED_WITH", "REFERENCES"],
                depth=1,
                limit=3,
            )
        except Exception:
            related = []
        for entry in related:
            related_code = (entry.get("card") or {}).get("cardCode")
            if related_code and related_code not in seen:
                seen.add(related_code)
                ordered.append(str(related_code))
            if len(ordered) >= top_k:
                return ordered[:top_k]
    return ordered[:top_k]


def context_from_items(items: list[dict[str, Any]], codes: list[str]) -> list[str]:
    """Konteks = jawaban yang dikembalikan + kartu pendukung (``related``)."""
    ordered: list[str] = []
    seen: set[str] = set()
    for code in codes:
        if code and code not in seen:
            seen.add(code)
            ordered.append(code)
    for item in items:
        for entry in item.get("related") or []:
            code = str(entry.get("card_code") or "")
            if code and code not in seen:
                seen.add(code)
                ordered.append(code)
    return ordered


def run_mode(
    mode: str,
    query: dict[str, Any],
    *,
    driver,
    qdrant,
    top_k: int,
    provider,
) -> tuple[list[str], list[str]]:
    started = time.perf_counter()
    items: list[dict[str, Any]] = []
    if mode == "vector":
        from src.vector.search import vector_search

        items = vector_search(
            query["query"],
            filters=query.get("filters") or None,
            top_k=top_k,
            client=qdrant,
        )
        codes = codes_from_items(items)[:top_k]
    elif mode == "graph":
        codes = graph_codes(driver, query, top_k, provider)
    elif mode == "hybrid":
        items = hybrid_search(
            query["query"],
            top_k=top_k,
            filters=(query.get("filters") or None) if provider.name == "gold" else None,
            driver=driver,
            vector_client=qdrant,
            expand=False,
            graph_provider=provider,
        )
        codes = codes_from_items(items)[:top_k]
    elif mode == "hybrid_expand":
        items = hybrid_search(
            query["query"],
            top_k=top_k,
            filters=(query.get("filters") or None) if provider.name == "gold" else None,
            driver=driver,
            vector_client=qdrant,
            expand=True,
            graph_provider=provider,
        )
        codes = codes_from_items(items)[:top_k]
    elif mode == "hybrid_weighted":
        codes = weighted_hybrid_codes(
            driver,
            qdrant,
            query,
            top_k,
            provider=provider,
            graph_weight=0.5,
        )
    elif mode == "semantic_first":
        codes = semantic_first_codes(driver, qdrant, query, top_k)
    elif mode == "intent_aware":
        items = intent_aware_search(
            query["query"],
            top_k=top_k,
            filters=query.get("filters") or None,
            driver=driver,
            vector_client=qdrant,
        )
        codes = codes_from_items(items)[:top_k]
    else:
        raise ValueError(f"Mode tidak dikenal: {mode}")
    elapsed_ms = (time.perf_counter() - started) * 1000
    query["_latency_ms"] = elapsed_ms
    return codes, context_from_items(items, codes)


def evaluate_one(
    mode: str,
    query: dict[str, Any],
    *,
    driver,
    qdrant,
    top_k: int,
    provider,
) -> dict[str, Any]:
    answerable = bool(query.get("answerable", True))
    relevant = {
        str(label["card_code"])
        for label in query.get("silver_labels", [])
        if label.get("card_code") and int(label.get("relevance", 1)) > 0
    }
    if not answerable or not relevant:
        return {
            "query_id": query["query_id"],
            "category": query.get("category"),
            "split": query.get("split"),
            "query": query["query"],
            "answerable": answerable,
            "skipped": True,
            "mode": mode,
            "top_k": top_k,
            "relevant_count": len(relevant),
            "retrieved": [],
            "context": [],
            "evidence": None,
            "metrics": None,
            "latency_ms": None,
        }

    provider.last_result = None
    started = time.perf_counter()
    retrieved, context = run_mode(
        mode,
        query,
        driver=driver,
        qdrant=qdrant,
        top_k=top_k,
        provider=provider,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    graph_meta = (
        provider.last_result.meta()
        if mode in {"graph", "hybrid", "hybrid_expand", "hybrid_weighted"}
        and provider.last_result is not None
        else {}
    )
    required_items = query.get("required_evidence")
    if required_items:
        required = {
            str(item["card_code"])
            for item in required_items
            if item.get("card_code")
        }
    else:
        # Tanpa metadata evidence eksplisit, bukti wajib = himpunan jawaban.
        required = set(relevant)
    metrics = {
        "recall@k": recall_at_k(retrieved, relevant, top_k),
        "precision@k": precision_at_k(retrieved, relevant, top_k),
        "precision_returned": precision_returned(retrieved, relevant, top_k),
        "mrr": mrr(retrieved, relevant),
        "ndcg@k": ndcg_at_k(retrieved, relevant, top_k),
    }
    evidence = {
        "evidence_recall": evidence_recall(context, required),
        "evidence_precision": evidence_precision(context, required),
        "evidence_completeness": evidence_completeness(context, required),
        "context_size": len(context),
        "returned_size": len(retrieved),
    }
    return {
        "query_id": query["query_id"],
        "category": query.get("category"),
        "split": query.get("split"),
        "query": query["query"],
        "answerable": answerable,
        "skipped": False,
        "mode": mode,
        "top_k": top_k,
        "relevant_count": len(relevant),
        "retrieved": retrieved,
        "context": context,
        "evidence": evidence,
        "metrics": metrics,
        "latency_ms": elapsed_ms,
        "graph_meta": graph_meta,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [record for record in records if not record["skipped"]]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in scored:
        by_category[str(record["category"])].append(record)

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        metrics = [row["metrics"] for row in rows if row["metrics"]]
        evidence = [row["evidence"] for row in rows if row.get("evidence")]
        latencies = [float(row["latency_ms"]) for row in rows if row["latency_ms"] is not None]
        return {
            "queries": len(rows),
            "recall@k": statistics.mean(item["recall@k"] for item in metrics) if metrics else 0.0,
            "precision@k": statistics.mean(item["precision@k"] for item in metrics) if metrics else 0.0,
            "precision_returned": statistics.mean(item["precision_returned"] for item in metrics) if metrics else 0.0,
            "mrr": statistics.mean(item["mrr"] for item in metrics) if metrics else 0.0,
            "ndcg@k": statistics.mean(item["ndcg@k"] for item in metrics) if metrics else 0.0,
            "evidence_recall": statistics.mean(item["evidence_recall"] for item in evidence) if evidence else 0.0,
            "evidence_precision": statistics.mean(item["evidence_precision"] for item in evidence) if evidence else 0.0,
            "evidence_completeness": statistics.mean(item["evidence_completeness"] for item in evidence) if evidence else 0.0,
            "context_size": statistics.mean(item["context_size"] for item in evidence) if evidence else 0.0,
            "latency_p50_ms": percentile(latencies, 0.50),
            "latency_p95_ms": percentile(latencies, 0.95),
        }

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in scored:
        split = record.get("split")
        if split:
            by_split[str(split)].append(record)

    return {
        "overall": aggregate(scored),
        "by_category": {
            category: aggregate(rows)
            for category, rows in sorted(by_category.items())
        },
        "by_split": {
            split: aggregate(rows) for split, rows in sorted(by_split.items())
        },
        "skipped": len(records) - len(scored),
    }


def main() -> int:
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Benchmark retrieval RuneTerraG.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mode", default="all", choices=(*MODES, "all"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--split",
        choices=("development", "evaluation"),
        default=None,
        help="hanya jalankan query pada split tertentu",
    )
    parser.add_argument(
        "--graph-provider",
        choices=("gold", "regex", "llm"),
        default="gold",
        help=(
            "sumber filter/Cypher graph: gold=query.filters benchmark, "
            "regex=parse_query_filters, llm=text-to-Cypher"
        ),
    )
    parser.add_argument(
        "--cypher-cache",
        type=Path,
        default=None,
        help="path cache JSONL untuk hasil text-to-Cypher",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    all_queries = read_queries(args.queries, args.limit)
    if args.split:
        all_queries = [
            query for query in all_queries if query.get("split") == args.split
        ]
    modes = list(MODES) if args.mode == "all" else [args.mode]
    qdrant = get_client()
    driver = GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
    )
    provider = build_provider(
        args.graph_provider,
        cache_path=str(args.cypher_cache) if args.cypher_cache else None,
    )
    results: dict[str, Any] = {
        "top_k": args.top_k,
        "queries_file": str(args.queries),
        "query_count": len(all_queries),
        "graph_provider": args.graph_provider,
        "modes": {},
    }
    try:
        driver.verify_connectivity()
        for mode in modes:
            records = [
                evaluate_one(
                    mode,
                    dict(query),
                    driver=driver,
                    qdrant=qdrant,
                    top_k=args.top_k,
                    provider=provider,
                )
                for query in all_queries
            ]
            results["modes"][mode] = {
                "records": records,
                "summary": summarize(records),
            }
            summary = results["modes"][mode]["summary"]["overall"]
            print(
                f"{mode:16s} "
                f"R@{args.top_k}={summary['recall@k']:.3f} "
                f"P@{args.top_k}={summary['precision@k']:.3f} "
                f"MRR={summary['mrr']:.3f} "
                f"nDCG@{args.top_k}={summary['ndcg@k']:.3f} "
                f"EvR={summary['evidence_recall']:.3f} "
                f"EvC={summary['evidence_completeness']:.3f} "
                f"Ctx={summary['context_size']:.1f} "
                f"p50={summary['latency_p50_ms']:.0f}ms "
                f"p95={summary['latency_p95_ms']:.0f}ms"
            )
    finally:
        driver.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
