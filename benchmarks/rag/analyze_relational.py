"""Audit pemilihan target pada query relasional.

Membedakan tiga hal yang sering tercampur:

- correct: target tepat dan relasinya dinyatakan
- correct_listed: kode target disebut, tetapi relasinya tidak dinyatakan
- wrong_variant: nama benar, kode salah (mis. level 2 dijawab kartu dasar)
- wrong_relation: menyebut kartu lain di konteks
- over_refusal: bukti ada tetapi model menolak
- unsupported: menyebut kartu di luar konteks

Contoh:
    python -m benchmarks.rag.analyze_relational \
        --answers benchmarks/rag/answers_b4b.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.rag.evaluate import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
CODE_RE = re.compile(r"\b(\d{2}[A-Z]{2}\d{3}(?:T\d+)?)\b")
REL_RE = re.compile(r"(level\s*2|level\s*dua|spell\s*champion|champion\s*spell)", re.IGNORECASE)
REFUSAL = ("bukti tidak cukup", "tidak cukup", "tidak ada kartu")

_SUBTYPE = {"LEVELS_INTO": "level_up", "CHAMPION_SPELL": "champion_spell"}


def classify(
    answer: str,
    target: str,
    seed: str | None,
    context: set[str],
    names: dict[str, str] | None = None,
) -> str:
    cited = set(CODE_RE.findall(answer or ""))
    lowered = (answer or "").lower()
    refusal = any(marker in lowered for marker in REFUSAL) or not lowered.strip()
    if target in cited:
        match = re.search(re.escape(target), answer)
        window = answer[max(0, match.start() - 90) : match.start()] if match else ""
        return "correct" if REL_RE.search(window) else "correct_listed"
    if refusal:
        return "over_refusal" if target in context else "refusal_ok"
    if cited & context:
        names = names or {}
        target_name = names.get(target, "")
        if target_name and any(
            names.get(code, "") == target_name for code in cited & context
        ):
            return "wrong_variant"
        return "wrong_relation"
    if cited:
        return "unsupported"
    return "no_answer"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit query relasional.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument(
        "--requests",
        type=Path,
        default=ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "benchmarks" / "queries_v0.2.jsonl",
    )
    parser.add_argument("--cards", type=Path, default=ROOT / "data" / "processed" / "cards.jsonl")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    cards = {c["cardCode"]: c for c in read_jsonl(args.cards)}
    requests = {r["query_id"]: r for r in read_jsonl(args.requests)}
    queries = {q["query_id"]: q for q in read_jsonl(args.queries)}
    answers = {a["query_id"]: a for a in read_jsonl(args.answers)}

    rows: list[dict[str, Any]] = []
    for query_id, query in queries.items():
        if query.get("category") != "associated_relation":
            continue
        request = requests.get(query_id, {})
        target = seed = None
        for item in request.get("required_evidence") or []:
            role = item.get("role")
            if role in _SUBTYPE:
                target = item["card_code"]
            elif role == "seed":
                seed = item["card_code"]
        if target is None:
            labels = [l["card_code"] for l in query.get("silver_labels") or []]
            if len(labels) == 1:
                target = labels[0]
        if target is None:
            continue
        text = str(query.get("query") or "").lower()
        subtype = "level_up" if text.startswith("level 2") else "champion_spell"
        context = set(request.get("context_codes") or [])
        answer = answers.get(query_id, {}).get("answer") or ""
        names = {
            code: str(cards.get(code, {}).get("name") or "").lower()
            for code in context
        }
        label = classify(answer, target, seed, context, names)
        rows.append(
            {
                "query_id": query_id,
                "query": query.get("query"),
                "subtype": subtype,
                "target": target,
                "target_name": cards.get(target, {}).get("name"),
                "seed": seed,
                "label": label,
                "answer": answer,
            }
        )

    for row in rows:
        row["target_hit"] = row["label"] in {"correct", "correct_listed"}
    counts = Counter((row["subtype"], row["label"]) for row in rows)
    total = Counter(row["subtype"] for row in rows)
    print(f"answers: {args.answers.name} ({len(rows)} query relasional)")
    for subtype in ("level_up", "champion_spell"):
        parts = [
            f"{label}={counts[(subtype, label)]}/{total[subtype]}"
            for label in (
                "correct",
                "correct_listed",
                "wrong_variant",
                "wrong_relation",
                "over_refusal",
                "refusal_ok",
                "unsupported",
                "no_answer",
            )
            if counts[(subtype, label)]
        ]
        hits = sum(1 for row in rows if row["subtype"] == subtype and row["target_hit"])
        print(f"  {subtype:16s} target_tepat={hits}/{total[subtype]}  " + " ".join(parts))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"details: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
