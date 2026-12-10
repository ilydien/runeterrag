"""Generate jawaban v0.4 dengan hybrid retrieval + API LLM.

Output satu baris per query dengan exact generation context, messages,
response status, dan metadata retrieval untuk RAGAS v2.

Contoh:
    python -m benchmarks.v04.generate_answers --limit 5
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from benchmarks.v04.retrieval import Retriever, card_code
from src.api import llm
from src.common import config
from src.generation.context import (
    CONTEXT_SCHEMA_VERSION,
    context_hash,
    serialize_card,
    serialize_contexts,
)
from src.generation.prompt import PROMPT_VERSION
from src.retrieval.graph_provider import build_provider
from src.retrieval.relation_evidence import collect_relation_evidence
from src.vector.load import get_client

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUERIES = ROOT / "benchmarks" / "queries_v0.4.jsonl"
DEFAULT_OUTPUT = (
    ROOT / "benchmarks" / "runs" / "v04" / "ragas_v2" / "generation_hybrid.jsonl"
)
_CODE_RE = re.compile(r"\b\d{2}[A-Z]{2}\d{3}(?:T\d+)?\b")

_OPERATION = {
    "entity_lookup": "filter",
    "structured_filter": "filter",
    "relational": "relation",
    "multi_hop": "relation",
    "semantic": "semantic",
    "mixed": "semantic",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_cards() -> dict[str, dict[str, Any]]:
    path = config.PROCESSED_DIR / "cards.jsonl"
    with path.open(encoding="utf-8") as handle:
        return {
            str(card["cardCode"]): card
            for line in handle
            if line.strip()
            for card in [json.loads(line)]
            if card.get("cardCode")
        }


def context_text(card: dict[str, Any]) -> str:
    """Representasi canonical kartu; dipakai juga oleh prompt generation."""
    return serialize_card(card)


def fallback_answer(cards: list[dict[str, Any]]) -> str:
    if not cards:
        return "Bukti tidak cukup."
    return "Kandidat hasil retrieval (belum diverifikasi generator): " + ", ".join(
        f"{card.get('name')} ({card.get('cardCode')})" for card in cards
    ) + "."


def response_status(answer: str, *, fallback_used: bool) -> str:
    """Status dari jalur eksekusi generation, bukan tebakan skor."""
    if fallback_used:
        return "fallback"
    normalized = answer.strip().lower()
    refusal_markers = (
        "bukti tidak cukup",
        "tidak dapat diverifikasi",
        "tidak dapat memastikan",
        "tidak mencantumkan informasi",
        "tidak memuat informasi",
    )
    if any(marker in normalized for marker in refusal_markers):
        return "refusal"
    return "normal"


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        str(row.get("query_id"))
        for row in read_jsonl(path)
        if row.get("query_id")
    }


def drop_ids(path: Path, query_ids: set[str]) -> None:
    """Hapus record terpilih agar ``--query-id`` bisa menggantinya."""
    if not path.exists() or not query_ids:
        return
    rows = [row for row in read_jsonl(path) if str(row.get("query_id")) not in query_ids]
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_one(
    query: dict[str, Any],
    *,
    retriever: Retriever,
    cards_by_code: dict[str, dict[str, Any]],
    driver: Any | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    ranked, retrieval_latency, graph_meta = retriever.run(query)
    retrieved_codes = list(ranked.get("hybrid") or [])
    cards = [cards_by_code[code] for code in retrieved_codes if code in cards_by_code]
    generation_codes = [card["cardCode"] for card in cards]
    relation_evidence = (
        collect_relation_evidence(driver, generation_codes)
        if driver and str(query.get("category")) in {"relational", "multi_hop"}
        else []
    )
    contexts = serialize_contexts(cards, relation_evidence)

    result = llm.generate_answer_result(
        str(query["query"]),
        cards,
        operation=_OPERATION.get(str(query.get("category")), "semantic"),
        relation_evidence=relation_evidence,
    )
    answer = result.answer
    fallback_used = answer is None
    if fallback_used:
        answer = fallback_answer(cards)
    status = response_status(answer, fallback_used=fallback_used)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    return {
        "query_id": query["query_id"],
        "category": query.get("category"),
        "split": query.get("split"),
        "question": query["query"],
        "answer": answer,
        "contexts": contexts,
        "retrieved_card_codes": retrieved_codes,
        "generation_card_codes": generation_codes,
        "generation_contexts": contexts,
        "generation_messages": [attempt.to_dict() for attempt in result.attempts],
        "context_count": len(cards),
        "context_hash": context_hash(contexts, relation_evidence=relation_evidence),
        "context_schema_version": CONTEXT_SCHEMA_VERSION,
        "generation_prompt_version": PROMPT_VERSION,
        "response_status": status,
        "relation_evidence": relation_evidence,
        "citations": sorted(set(_CODE_RE.findall(answer))),
        "card_codes": generation_codes,
        "cards": [
            {"cardCode": card["cardCode"], "name": card.get("name")}
            for card in cards
        ],
        "retrieval_mode": "hybrid",
        "retrieval_candidates": {
            "vector": ranked.get("vector") or [],
            "graph": ranked.get("graph") or [],
            "hybrid": retrieved_codes,
        },
        "retrieval_latency_ms": retrieval_latency,
        "graph_meta": graph_meta,
        "latency_ms": elapsed_ms,
        "llm_used": result.answer is not None,
        "generation_model": config.API_LLM_MODEL,
        "prompt_version": PROMPT_VERSION,
        "error": result.error,
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate jawaban v0.4 via hybrid + API.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=("development", "evaluation"), default=None)
    parser.add_argument(
        "--query-id",
        action="append",
        default=None,
        help="batasi ke query_id tertentu; boleh diulang",
    )
    parser.add_argument("--cypher-cache", type=Path, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="hapus output lama sebelum mulai",
    )
    args = parser.parse_args(argv)

    queries = read_jsonl(args.queries)
    if args.split:
        queries = [query for query in queries if query.get("split") == args.split]
    if args.query_id:
        wanted = set(args.query_id)
        queries = [query for query in queries if str(query.get("query_id")) in wanted]
    if args.limit is not None:
        queries = queries[: max(0, args.limit)]

    if args.overwrite and args.output.exists():
        args.output.unlink()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.query_id and not args.overwrite:
        drop_ids(args.output, set(args.query_id))
    done = existing_ids(args.output)

    driver = GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
    )
    qdrant = get_client()
    provider = build_provider(
        config.CYPHER_PROVIDER,
        cache_path=str(args.cypher_cache) if args.cypher_cache else None,
    )
    retriever = Retriever(
        driver=driver,
        qdrant=qdrant,
        provider=provider,
        top_k=args.top_k,
        strict_cypher=True,
    )
    cards_by_code = load_cards()
    generated = 0
    try:
        for index, query in enumerate(queries, start=1):
            if str(query["query_id"]) in done:
                continue
            record = generate_one(
                query,
                retriever=retriever,
                cards_by_code=cards_by_code,
                driver=driver,
            )
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            generated += 1
            print(
                f"[{index}/{len(queries)}] {query['query_id']} "
                f"{query.get('category')} cards={len(record['card_codes'])} "
                f"llm={record['llm_used']} {record['latency_ms']:.0f}ms"
            )
    finally:
        driver.close()

    print(f"generated={generated} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
