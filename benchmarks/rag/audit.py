"""Audit perubahan jawaban antara dua konfigurasi (mis. B2c vs B3).

Mencetak query yang membaik, memburuk, dan berubah perilaku refusal, beserta
cuplikan jawabannya. Dipakai untuk menjawab "apakah perubahannya nyata atau
cuma format".

Contoh:
    python -m benchmarks.rag.audit \
        --answers benchmarks/rag/answers_b3.jsonl \
        --compare benchmarks/rag/answers_b2c.jsonl \
        --output benchmarks/rag/audit_b3_vs_b2c.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.rag.evaluate import (
    build_name_index,
    build_name_pattern,
    read_jsonl,
    score_answer,
)

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path, required: dict[str, Any], scorer) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    for row in rows:
        row.setdefault("required_evidence", required.get(str(row["query_id"]), []))
    return {row["query_id"]: (row, scorer(row)) for row in rows}


def brief(row: dict[str, Any], limit: int = 220) -> str:
    return (row.get("answer") or "").replace("\n", " ")[:limit]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit perubahan jawaban.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--compare", type=Path, required=True)
    parser.add_argument(
        "--requests",
        type=Path,
        default=ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl",
    )
    parser.add_argument("--cards", type=Path, default=ROOT / "data" / "processed" / "cards.jsonl")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--show", type=int, default=6)
    args = parser.parse_args(argv)

    cards = read_jsonl(args.cards)
    corpus = {str(card["cardCode"]) for card in cards}
    name_index = build_name_index(cards)
    name_pattern = build_name_pattern(list(name_index))
    name_of = {
        str(card["cardCode"]): str(card.get("name") or "").lower() for card in cards
    }
    required = {
        str(row["query_id"]): row.get("required_evidence") or []
        for row in read_jsonl(args.requests)
    }

    def scorer(row: dict[str, Any]) -> dict[str, Any]:
        return score_answer(
            row,
            corpus,
            name_index=name_index,
            name_pattern=name_pattern,
            name_of=name_of,
        )

    new = load(args.answers, required, scorer)
    old = load(args.compare, required, scorer)
    shared = [query_id for query_id in new if query_id in old]

    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    refusal_flip: list[dict[str, Any]] = []
    for query_id in shared:
        new_row, new_score = new[query_id]
        old_row, old_score = old[query_id]
        delta = new_score["entity_grounded_rate"] - old_score["entity_grounded_rate"]
        record = {
            "query_id": query_id,
            "category": new_row.get("category"),
            "query": new_row.get("query"),
            "delta_entity_grounded": round(delta, 3),
            "old_answer": brief(old_row),
            "new_answer": brief(new_row),
            "old_refusal": old_score["refusal"],
            "new_refusal": new_score["refusal"],
        }
        if delta > 1e-9:
            improved.append(record)
        elif delta < -1e-9:
            regressed.append(record)
        if old_score["refusal"] != new_score["refusal"]:
            refusal_flip.append(record)

    improved.sort(key=lambda item: item["delta_entity_grounded"], reverse=True)
    regressed.sort(key=lambda item: item["delta_entity_grounded"])

    print(f"dibandingkan {len(shared)} query")
    print(f"membaik (entity grounding naik): {len(improved)}")
    print(f"memburuk (entity grounding turun): {len(regressed)}")
    print(f"perubahan refusal: {len(refusal_flip)}")

    for title, rows in (
        ("MEMBAIK", improved[: args.show]),
        ("MEMBURUK", regressed[: args.show]),
        ("REFUSAL BERUBAH", refusal_flip[: args.show]),
    ):
        print(f"\n{title}")
        for item in rows:
            print(f"  [{item['category']}] {item['query_id']}: {item['query']}")
            print(f"    lama: {item['old_answer']}")
            print(f"    baru: {item['new_answer']}")

    result = {
        "answers": str(args.answers),
        "compare": str(args.compare),
        "shared": len(shared),
        "improved": improved,
        "regressed": regressed,
        "refusal_flip": refusal_flip,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nresults: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
