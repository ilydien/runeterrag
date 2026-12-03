"""Sampler audit manual claim grounding.

Menghasilkan sampel terstratifikasi dari jawaban model. Sampel sengaja memuat
kegagalan, bukan hanya jawaban yang terlihat baik.

Label yang dipakai:

- supported: klaim didukung penuh oleh konteks
- partially_supported: sebagian klaim didukung, sebagian tidak
- unsupported: klaim tidak didukung konteks
- contradicted: klaim bertentangan dengan konteks
- unverifiable: konteks tidak cukup untuk menilai

Contoh:
    python -m benchmarks.rag.claim_audit --answers benchmarks/rag/answers_b4b.jsonl \
        --sample 24 --output benchmarks/rag/claim_audit_b4b.jsonl
    python -m benchmarks.rag.claim_audit --report benchmarks/rag/claim_audit_b4b.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from benchmarks.rag.analyze_relational import classify
from benchmarks.rag.evaluate import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
LABELS = (
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
    "unverifiable",
)


def build_sample(
    answers: Path,
    requests: Path,
    per_category: int,
    seed: int,
    include_failures: Path | None,
) -> list[dict[str, Any]]:
    req = {r["query_id"]: r for r in read_jsonl(requests)}
    rows = read_jsonl(answers)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row.get("category"))].append(row)

    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    for category, items in sorted(by_category.items()):
        rng.shuffle(items)
        picked.extend(items[:per_category])

    if include_failures and include_failures.exists():
        failures = {r["query_id"] for r in read_jsonl(include_failures)}
        seen = {item["query_id"] for item in picked}
        for row in rows:
            if row["query_id"] in failures and row["query_id"] not in seen:
                picked.append(row)

    sample = []
    for row in picked:
        request = req.get(row["query_id"], {})
        sample.append(
            {
                "query_id": row["query_id"],
                "category": row.get("category"),
                "query": row.get("query"),
                "answer": row.get("answer"),
                "context_codes": row.get("context_codes") or [],
                "required_evidence": request.get("required_evidence") or [],
                "model": row.get("model"),
                "label": None,
                "evidence": None,
                "reason": None,
            }
        )
    return sample


def report(path: Path) -> int:
    rows = read_jsonl(path)
    labelled = [row for row in rows if row.get("label")]
    print(f"sampel: {len(rows)}, sudah dilabeli: {len(labelled)}")
    if not labelled:
        return 0
    counts = Counter(row["label"] for row in labelled)
    for label in LABELS:
        count = counts.get(label, 0)
        print(f"  {label:20s} {count:2d}  {count / len(labelled):.2%}")
    by_category: dict[str, Counter] = defaultdict(Counter)
    for row in labelled:
        by_category[str(row.get("category"))][row["label"]] += 1
    print("\nper kategori")
    for category, counter in sorted(by_category.items()):
        total = sum(counter.values())
        supported = counter.get("supported", 0) + counter.get("partially_supported", 0)
        print(f"  {category:20s} n={total:2d} supported+partial={supported}/{total}")
    missing = [row["query_id"] for row in rows if not row.get("label")]
    if missing:
        print(f"\nbelum dilabeli: {', '.join(missing)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit manual claim grounding.")
    parser.add_argument("--answers", type=Path)
    parser.add_argument(
        "--requests",
        type=Path,
        default=ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl",
    )
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--include-failures", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.report:
        return report(args.report)
    if not args.answers or not args.output:
        parser.error("butuh --answers dan --output, atau --report")

    sample = build_sample(
        args.answers,
        args.requests,
        args.per_category,
        args.seed,
        args.include_failures,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in sample:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(sample)} samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
