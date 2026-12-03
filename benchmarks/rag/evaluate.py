"""Evaluasi jawaban generasi tanpa LLM judge.

Yang diukur hanya hal yang bisa diverifikasi dari data:

- apakah sitasi menunjuk kartu yang benar-benar ada,
- apakah sitasi berasal dari konteks (proxy grounding, bukan faithfulness penuh),
- berapa bukti wajib yang benar-benar dikutip,
- apakah sistem menolak saat konteks tidak memadai.

Kualitas bahasa dan kebenaran klaim tetap butuh RAGAS atau penilaian manusia.

Contoh:
    python -m benchmarks.rag.evaluate --answers benchmarks/rag/answers_b2.jsonl
    python -m benchmarks.rag.evaluate \
        --answers benchmarks/rag/answers_b3.jsonl \
        --compare benchmarks/rag/answers_b2.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

_CODE_RE = re.compile(r"\b(\d{2}[A-Z]{2}\d{3}(?:T\d+)?)\b")
_REFUSAL_MARKERS = (
    "bukti tidak cukup",
    "tidak cukup",
    "tidak ada kartu",
    "tidak ditemukan",
    "tidak dapat dijawab",
    "konteks tidak",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cited_codes(answer: str) -> set[str]:
    return set(_CODE_RE.findall(answer or ""))


def is_refusal(answer: str) -> bool:
    lowered = (answer or "").lower()
    if not lowered.strip():
        return True
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def evidence_codes(items: Any) -> set[str]:
    """Terima daftar string maupun objek ``{"card_code": ...}``."""
    codes: set[str] = set()
    for item in items or []:
        if isinstance(item, dict):
            code = item.get("card_code") or item.get("cardCode")
        else:
            code = item
        if code:
            codes.add(str(code))
    return codes


def build_name_index(cards: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Peta nama kartu (lowercase) ke seluruh cardCode dengan nama itu.

    Nama yang juga merupakan kata di nama region dilewati. Contohnya kartu
    "Shadow" bertabrakan dengan region "Shadow Isles", dan tanpa filter ini
    nama region di dalam jawaban terhitung sebagai entitas di luar konteks.
    """
    region_tokens: set[str] = set()
    for card in cards:
        for region in card.get("regions") or []:
            region_tokens.update(
                token.lower() for token in str(region).replace("&", " ").split()
            )
    index: dict[str, set[str]] = defaultdict(set)
    for card in cards:
        name = str(card.get("name") or "").strip().lower()
        code = card.get("cardCode")
        if name and code and name not in region_tokens:
            index[name].add(str(code))
    return dict(index)


def build_name_pattern(names: list[str]) -> re.Pattern[str] | None:
    """Satu regex alternasi untuk semua nama, terpanjang lebih dulu."""
    usable = [name for name in names if len(name) >= 3]
    if not usable:
        return None
    ordered = sorted(usable, key=len, reverse=True)
    alternation = "|".join(re.escape(name) for name in ordered)
    return re.compile(rf"(?<![a-z0-9])(?:{alternation})(?![a-z0-9])", re.IGNORECASE)


def mentioned_names(
    answer: str,
    pattern: re.Pattern[str] | None,
) -> set[str]:
    """Nama kartu yang disebut di dalam jawaban (lowercase)."""
    if pattern is None:
        return set()
    return {match.group(0).lower() for match in pattern.finditer(answer or "")}


def mentioned_codes(
    names: set[str],
    index: dict[str, set[str]],
) -> set[str]:
    """Gabungkan cardCode dari nama yang disebut."""
    codes: set[str] = set()
    for name in names:
        codes |= index.get(name, set())
    return codes


def score_answer(
    row: dict[str, Any],
    corpus: set[str],
    *,
    name_index: dict[str, set[str]] | None = None,
    name_pattern: re.Pattern[str] | None = None,
    name_of: dict[str, str] | None = None,
    labels: set[str] | None = None,
) -> dict[str, Any]:
    answer = row.get("answer") or ""
    context = {str(code) for code in row.get("context_codes") or []}
    cited = cited_codes(answer)
    grounded = cited & context
    valid = cited & corpus
    required = evidence_codes(row.get("required_evidence"))
    required = required or context
    refusal = is_refusal(answer)
    answerable = bool(row.get("answerable", True))

    index = name_index or {}
    names = name_of or {}
    named = mentioned_names(answer, name_pattern)
    # Nama boleh merujuk ke beberapa cardCode (kartu dasar dan level 2).
    # Sebuah nama dianggap grounded bila salah satu cardCode-nya ada di konteks.
    named_grounded = {name for name in named if index.get(name, set()) & context}
    named_hallucinated = named - named_grounded

    # Pemisahan yang diminta audit:
    # - variant mismatch: kartu tepatnya tidak ada di konteks, tetapi nama
    #   entitasnya ada (mis. menyitir level 2 padahal konteks hanya versi dasar);
    # - unknown entity: nama entitasnya sendiri tidak ada di konteks.
    context_names = {names.get(code, "") for code in context} - {""}
    variant_ok = 0
    variant_mismatch = 0
    unknown_entity = 0
    for code in cited:
        if code in context:
            variant_ok += 1
        elif names.get(code) in context_names:
            variant_mismatch += 1
        else:
            unknown_entity += 1

    named_codes = mentioned_codes(named, index)
    entities = cited | named_codes
    entity_grounded = (grounded) | mentioned_codes(named_grounded, index)
    mention_units = len(cited) + len(named)
    grounded_units = len(grounded) + len(named_grounded)

    # Ketepatan jawaban terhadap label silver, bukan sekadar kehadiran di
    # konteks. Konteks bisa memuat kartu dasar dan level 2 sekaligus, jadi
    # "grounded" belum tentu "benar".
    answer_labels = {str(code) for code in (labels or set())}
    cited_correct = cited & answer_labels
    # Jawaban tanpa sitasi pada query berlabel dihitung 0, bukan dilewati,
    # supaya ringkasan dan uji berpasangan memakai definisi yang sama.
    if answer_labels:
        label_precision = len(cited_correct) / len(cited) if cited else 0.0
    else:
        label_precision = None
    label_recall = (
        len(cited_correct) / len(answer_labels) if answer_labels else None
    )

    return {
        "query_id": row["query_id"],
        "category": row.get("category"),
        "split": row.get("split"),
        "answerable": answerable,
        "n_cited": len(cited),
        "n_grounded": len(grounded),
        "n_hallucinated": len(cited - context),
        "n_invalid": len(cited - corpus),
        "grounded_rate": (len(grounded) / len(cited)) if cited else 0.0,
        "n_variant_ok": variant_ok,
        "n_variant_mismatch": variant_mismatch,
        "n_unknown_entity": unknown_entity,
        "variant_grounded_rate": (
            variant_ok / (variant_ok + variant_mismatch)
            if (variant_ok + variant_mismatch)
            else 0.0
        ),
        "n_entities": mention_units,
        "entity_grounded_rate": (
            grounded_units / mention_units if mention_units else 0.0
        ),
        "n_entity_hallucinated": len(cited - context) + len(named_hallucinated),
        "evidence_cited_recall": (
            len(required & entities) / len(required) if required else 0.0
        ),
        "context_citation_coverage": (
            len(context & entities) / len(context) if context else 0.0
        ),
        "label_precision": label_precision,
        "label_recall": label_recall,
        "n_labels": len(answer_labels),
        "refusal": refusal,
        "refusal_correct": (refusal if not answerable else not refusal),
        "answer_chars": len(answer),
        "latency_ms": row.get("latency_ms"),
        "error": bool(row.get("error")),
    }


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [
        float(row["latency_ms"])
        for row in rows
        if row.get("latency_ms") is not None and not row.get("error")
    ]
    return {
        "queries": len(rows),
        "errors": sum(1 for row in rows if row.get("error")),
        "mean_citations": _mean([row["n_cited"] for row in rows]),
        "grounded_rate": _mean([row["grounded_rate"] for row in rows]),
        "entity_grounded_rate": _mean(
            [row["entity_grounded_rate"] for row in rows]
        ),
        "hallucinated_answers": sum(1 for row in rows if row["n_hallucinated"] > 0),
        "entity_hallucinated_answers": sum(
            1 for row in rows if row["n_entity_hallucinated"] > 0
        ),
        "variant_mismatch_total": sum(row["n_variant_mismatch"] for row in rows),
        "unknown_entity_total": sum(row["n_unknown_entity"] for row in rows),
        "variant_grounded_rate": _mean(
            [row["variant_grounded_rate"] for row in rows if row["n_cited"]]
        ),
        "invalid_citations": sum(1 for row in rows if row["n_invalid"] > 0),
        "no_citation": sum(1 for row in rows if row["n_cited"] == 0),
        "evidence_cited_recall": _mean(
            [row["evidence_cited_recall"] for row in rows]
        ),
        "label_precision": _mean(
            [row["label_precision"] for row in rows if row.get("label_precision") is not None]
        ),
        "label_recall": _mean(
            [row["label_recall"] for row in rows if row.get("label_recall") is not None]
        ),
        "context_citation_coverage": _mean(
            [row["context_citation_coverage"] for row in rows]
        ),
        "refusal_rate": _mean([1.0 if row["refusal"] else 0.0 for row in rows]),
        "refusal_accuracy": _mean(
            [1.0 if row["refusal_correct"] else 0.0 for row in rows]
        ),
        "mean_answer_chars": _mean([row["answer_chars"] for row in rows]),
        "latency_p50_ms": statistics.median(latencies) if latencies else 0.0,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row.get("category"))].append(row)
        if row.get("split"):
            by_split[str(row["split"])].append(row)
    return {
        "overall": aggregate(rows),
        "by_category": {
            key: aggregate(value) for key, value in sorted(by_category.items())
        },
        "by_split": {key: aggregate(value) for key, value in sorted(by_split.items())},
    }


def paired_test(
    left: list[float],
    right: list[float],
    *,
    resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Uji berpasangan: bootstrap CI untuk selisih mean dan sign test.

    Tidak memakai scipy supaya tidak menambah dependensi.
    """
    if len(left) != len(right):
        raise ValueError("pasangan harus sama panjang")
    if not left:
        raise ValueError("tidak ada pasangan")
    diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    observed = float(diff.mean())

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[indices].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    positives = int((diff > 0).sum())
    negatives = int((diff < 0).sum())
    ties = int((diff == 0).sum())
    n = positives + negatives
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(0, min(positives, negatives) + 1))
        p_value = min(1.0, 2 * tail / (2**n))

    return {
        "pairs": int(len(diff)),
        "mean_diff": observed,
        "ci95": [float(low), float(high)],
        "wins": positives,
        "losses": negatives,
        "ties": ties,
        "sign_test_p": p_value,
    }


def _metric_vectors(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> dict[str, tuple[list[float], list[float]]]:
    """Pasangkan hanya query yang punya nilai valid pada kedua sisi.

    Mengganti nilai kosong dengan 0.0 akan mengencerkan selisih, karena query
    out-of-scope tidak punya label dan seharusnya tidak ikut diuji.
    """
    accessors = {
        "grounded_rate": lambda row: row["grounded_rate"],
        "entity_grounded_rate": lambda row: row["entity_grounded_rate"],
        "evidence_cited_recall": lambda row: row["evidence_cited_recall"],
        "label_precision": lambda row: row["label_precision"],
        "refusal_correct": lambda row: 1.0 if row["refusal_correct"] else 0.0,
    }
    result: dict[str, tuple[list[float], list[float]]] = {}
    for name, accessor in accessors.items():
        a: list[float] = []
        b: list[float] = []
        for left_row, right_row in zip(left, right, strict=True):
            left_value = accessor(left_row)
            right_value = accessor(right_row)
            if left_value is None or right_value is None:
                continue
            a.append(float(left_value))
            b.append(float(right_value))
        result[name] = (a, b)
    return result


def print_table(title: str, summary: dict[str, Any]) -> None:
    overall = summary["overall"]
    print(f"\n{title}")
    print(
        f"  n={overall['queries']} errors={overall['errors']} "
        f"grounded={overall['grounded_rate']:.3f} "
        f"entity_grounded={overall['entity_grounded_rate']:.3f} "
        f"evCited={overall['evidence_cited_recall']:.3f} "
        f"labelP={overall['label_precision']:.3f} "
        f"no_citation={overall['no_citation']} "
        f"hallucinated={overall['hallucinated_answers']} "
        f"entity_hallucinated={overall['entity_hallucinated_answers']} "
        f"variant_mismatch={overall['variant_mismatch_total']} "
        f"unknown_entity={overall['unknown_entity_total']} "
        f"refusal_acc={overall['refusal_accuracy']:.3f} "
        f"p50={overall['latency_p50_ms']:.0f}ms"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluasi jawaban generasi.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="file jawaban pembanding untuk uji berpasangan",
    )
    parser.add_argument(
        "--requests",
        type=Path,
        default=ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl",
        help="dipakai untuk mengambil required_evidence",
    )
    parser.add_argument("--cards", type=Path, default=ROOT / "data" / "processed" / "cards.jsonl")
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "benchmarks" / "queries_v0.2.jsonl",
        help="sumber label silver untuk ketepatan jawaban",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    corpus_cards = read_jsonl(args.cards)
    corpus = {str(card["cardCode"]) for card in corpus_cards}
    name_index = build_name_index(corpus_cards)
    name_pattern = build_name_pattern(list(name_index))
    name_of = {
        str(card["cardCode"]): str(card.get("name") or "").lower()
        for card in corpus_cards
    }
    required = {
        str(row["query_id"]): row.get("required_evidence") or []
        for row in read_jsonl(args.requests)
    }
    labels = {
        str(row["query_id"]): {
            str(label["card_code"])
            for label in row.get("silver_labels") or []
            if label.get("card_code")
        }
        for row in read_jsonl(args.queries)
    }

    raw = read_jsonl(args.answers)
    for row in raw:
        row.setdefault("required_evidence", required.get(str(row["query_id"]), []))
    scored = [
        score_answer(
            row,
            corpus,
            name_index=name_index,
            name_pattern=name_pattern,
            name_of=name_of,
            labels=labels.get(str(row["query_id"])),
        )
        for row in raw
    ]
    summary = summarize(scored)
    print_table(f"answers: {args.answers.name}", summary)

    print("\n  per kategori")
    for category, stats in summary["by_category"].items():
        print(
            f"    {category:20s} n={stats['queries']:2d} "
            f"grounded={stats['grounded_rate']:.3f} "
            f"entity_grounded={stats['entity_grounded_rate']:.3f} "
            f"evCited={stats['evidence_cited_recall']:.3f} "
            f"refusal_acc={stats['refusal_accuracy']:.3f}"
        )

    result: dict[str, Any] = {"answers": str(args.answers), "summary": summary}

    if args.compare:
        other_raw = read_jsonl(args.compare)
        for row in other_raw:
            row.setdefault("required_evidence", required.get(str(row["query_id"]), []))
        other_scored = [
            score_answer(
                row,
                corpus,
                name_index=name_index,
                name_pattern=name_pattern,
                name_of=name_of,
                labels=labels.get(str(row["query_id"])),
            )
            for row in other_raw
        ]
        left = {row["query_id"]: row for row in scored}
        right = {row["query_id"]: row for row in other_scored}
        shared = [query_id for query_id in left if query_id in right]
        left_rows = [left[query_id] for query_id in shared]
        right_rows = [right[query_id] for query_id in shared]
        print_table(f"compare: {args.compare.name}", summarize(other_scored))
        comparisons = {
            name: paired_test(list(a), list(b))
            for name, (a, b) in _metric_vectors(left_rows, right_rows).items()
        }
        print(f"\n  uji berpasangan (kiri = {args.answers.name})")
        for name, stats in comparisons.items():
            print(
                f"    {name:24s} n={stats['pairs']:2d} diff={stats['mean_diff']:+.3f} "
                f"CI95=[{stats['ci95'][0]:+.3f},{stats['ci95'][1]:+.3f}] "
                f"W/L/T={stats['wins']}/{stats['losses']}/{stats['ties']} "
                f"p={stats['sign_test_p']:.4f}"
            )
        result["comparison"] = comparisons

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nresults: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
