"""Ekspor request generasi dari hasil retrieval yang sudah ada.

Tahap retrieval dan tahap generasi sengaja dipisah supaya generasi bisa
dijalankan ulang, dipindah ke mesin lain, dan dibekukan sebagai artefak.
Modul ini tidak menyentuh Neo4j maupun Qdrant; kandidat kartu diambil dari
``data/processed/cards.jsonl`` dan daftar kode dari file hasil benchmark.

Contoh:
    python -m benchmarks.rag.export_requests \
        --results benchmarks/results/v0.2_extended.json \
        --queries benchmarks/queries_v0.2.jsonl \
        --mode intent_aware \
        --output benchmarks/rag/requests_v0.2.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.generation.variants import annotate_cards

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

_KEEP_FIELDS = (
    "cardCode",
    "name",
    "type",
    "supertype",
    "regions",
    "cost",
    "attack",
    "health",
    "keywords",
    "descriptionRaw",
    "levelupDescriptionRaw",
    "set",
    "rarity",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def trim_card(card: dict[str, Any]) -> dict[str, Any]:
    payload = {key: card[key] for key in _KEEP_FIELDS if card.get(key) not in (None, "")}
    payload["card_code"] = payload.get("cardCode")
    return payload


def build_requests(
    results: dict[str, Any],
    queries: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    *,
    mode: str,
    context_limit: int,
    edges: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records = results["modes"][mode]["records"]
    requests: list[dict[str, Any]] = []
    for record in records:
        query_id = str(record["query_id"])
        query = queries.get(query_id, {})
        answerable = bool(query.get("answerable", True))
        if record.get("skipped") and answerable:
            continue
        context_codes = [
            str(code)
            for code in (record.get("context") or record.get("retrieved") or [])
            if code and str(code) in cards
        ][:context_limit]
        if answerable and not context_codes:
            continue
        payloads = [trim_card(cards[code]) for code in context_codes]
        if edges:
            payloads = annotate_cards(payloads, edges)
        requests.append(
            {
                "request_id": query_id,
                "query_id": query_id,
                "query": record["query"],
                "category": record.get("category"),
                "split": record.get("split") or query.get("split"),
                "language": query.get("language", "id"),
                "answerable": answerable,
                "required_evidence": query.get("required_evidence") or [],
                "context_codes": context_codes,
                "cards": payloads,
            }
        )
    return requests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ekspor request generasi.")
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "v0.2_extended.json",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "benchmarks" / "queries_v0.2.jsonl",
    )
    parser.add_argument("--mode", default="intent_aware")
    parser.add_argument("--context-limit", type=int, default=8)
    parser.add_argument("--cards", type=Path, default=PROCESSED / "cards.jsonl")
    parser.add_argument("--edges", type=Path, default=PROCESSED / "edges.jsonl")
    parser.add_argument(
        "--annotate-graph",
        action="store_true",
        help="tambahkan penanda variant dari edge graph",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl",
    )
    args = parser.parse_args(argv)

    results = json.loads(args.results.read_text(encoding="utf-8"))
    if args.mode not in results.get("modes", {}):
        raise SystemExit(f"mode {args.mode} tidak ada di {args.results}")
    queries = {str(q["query_id"]): q for q in read_jsonl(args.queries)}
    cards = {str(card["cardCode"]): card for card in read_jsonl(args.cards)}
    edges = read_jsonl(args.edges) if args.annotate_graph else None

    requests = build_requests(
        results,
        queries,
        cards,
        mode=args.mode,
        context_limit=args.context_limit,
        edges=edges,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for request in requests:
            handle.write(json.dumps(request, ensure_ascii=False) + "\n")

    categories: dict[str, int] = {}
    for request in requests:
        key = str(request.get("category"))
        categories[key] = categories.get(key, 0) + 1
    print(f"wrote {len(requests)} requests to {args.output}")
    for category, count in sorted(categories.items()):
        print(f"  {category}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
