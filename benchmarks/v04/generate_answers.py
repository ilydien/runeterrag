"""Generate jawaban v0.4 dengan hybrid retrieval + API LLM.

Output satu baris per query, siap dipakai evaluasi RAGAS:

    user_input, response, retrieved_contexts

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
from src.generation.prompt import PROMPT_VERSION
from src.retrieval.graph_provider import build_provider
from src.vector.load import get_client

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUERIES = ROOT / "benchmarks" / "queries_v0.4.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "runs" / "v04" / "generation_hybrid.jsonl"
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
    """Representasi kartu yang cukup kaya untuk faithfulness RAGAS."""
    parts = [f"{card.get('name')} ({card.get('cardCode')})"]
    if card.get("type"):
        parts.append(f"type={card['type']}")
    if card.get("supertype"):
        parts.append(f"supertype={card['supertype']}")
    if card.get("regions"):
        parts.append(f"regions={', '.join(card['regions'])}")
    if card.get("cost") is not None:
        parts.append(f"cost={card['cost']}")
    if card.get("attack") or card.get("health"):
        parts.append(f"stats={card.get('attack', 0)}/{card.get('health', 0)}")
    if card.get("keywords"):
        parts.append(f"keywords={', '.join(card['keywords'])}")
    if card.get("subtypes"):
        parts.append(f"subtypes={', '.join(card['subtypes'])}")
    if card.get("descriptionRaw"):
        parts.append(f"text={card['descriptionRaw']}")
    if card.get("levelupDescriptionRaw"):
        parts.append(f"levelup={card['levelupDescriptionRaw']}")
    return " | ".join(parts)


def fallback_answer(cards: list[dict[str, Any]]) -> str:
    if not cards:
        return "Bukti tidak cukup."
    return "Kartu yang relevan: " + ", ".join(
        f"{card.get('name')} ({card.get('cardCode')})" for card in cards
    ) + "."


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        str(row.get("query_id"))
        for row in read_jsonl(path)
        if row.get("query_id")
    }


def generate_one(
    query: dict[str, Any],
    *,
    retriever: Retriever,
    cards_by_code: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter()
    ranked, retrieval_latency, graph_meta = retriever.run(query)
    codes = ranked.get("hybrid") or []
    cards = [cards_by_code[code] for code in codes if code in cards_by_code]
    contexts = [context_text(card) for card in cards]

    answer = llm.generate_answer(
        str(query["query"]),
        cards,
        operation=_OPERATION.get(str(query.get("category")), "semantic"),
    )
    llm_used = answer is not None
    if not answer:
        answer = fallback_answer(cards)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    return {
        "query_id": query["query_id"],
        "category": query.get("category"),
        "split": query.get("split"),
        "question": query["query"],
        "answer": answer,
        "contexts": contexts,
        "citations": sorted(set(_CODE_RE.findall(answer))),
        "card_codes": [card["cardCode"] for card in cards],
        "cards": [
            {"cardCode": card["cardCode"], "name": card.get("name")}
            for card in cards
        ],
        "retrieval_mode": "hybrid",
        "retrieval_candidates": {
            "vector": ranked.get("vector") or [],
            "graph": ranked.get("graph") or [],
            "hybrid": codes,
        },
        "retrieval_latency_ms": retrieval_latency,
        "graph_meta": graph_meta,
        "latency_ms": elapsed_ms,
        "llm_used": llm_used,
        "generation_model": config.API_LLM_MODEL,
        "prompt_version": PROMPT_VERSION,
        "error": None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate jawaban v0.4 via hybrid + API.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=("development", "evaluation"), default=None)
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
    if args.limit is not None:
        queries = queries[: max(0, args.limit)]

    if args.overwrite and args.output.exists():
        args.output.unlink()
    args.output.parent.mkdir(parents=True, exist_ok=True)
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
