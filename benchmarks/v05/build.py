"""Perakitan dataset v0.5 dan validasi independen."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.v04.corpus import Corpus
from benchmarks.v04.schema import label, validate_dataset
from benchmarks.v05.context import annotation_context
from benchmarks.v05.specs import (
    MIXED_CONSTRAINTS,
    SEMANTIC_SPECS,
    SemanticSpec,
    constraint_description,
    mixed_pair_id,
    mixed_query_text,
)

ROOT = Path(__file__).resolve().parents[2]
V04_QUERIES = ROOT / "benchmarks" / "queries_v0.4.jsonl"
V05_QUERIES = ROOT / "benchmarks" / "queries_v0.5.jsonl"
CATEGORIES = (
    "entity_lookup",
    "structured_filter",
    "relational",
    "multi_hop",
    "semantic",
    "mixed",
)
OBJECTIVE_CATEGORIES = ("entity_lookup", "structured_filter", "relational", "multi_hop")
FORBIDDEN_TOP_LEVEL = ("filters", "reference_filters", "required_evidence")
CORPUS_VERSION = "ddragon_7_11_0"


class EmptyMixedError(RuntimeError):
    pass


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_objective_records(path: Path | str = V04_QUERIES) -> list[dict[str, Any]]:
    records = [
        copy.deepcopy(record)
        for record in read_jsonl(Path(path))
        if record.get("category") in OBJECTIVE_CATEGORIES
    ]
    counts = Counter(record["category"] for record in records)
    if len(records) != 80 or any(counts[category] != 20 for category in OBJECTIVE_CATEGORIES):
        raise ValueError(f"query objektif v0.4 tidak lengkap: {dict(counts)}")
    order = {category: index for index, category in enumerate(CATEGORIES)}
    return sorted(records, key=lambda record: (order[record["category"]], record["query_id"]))


def semantic_record(
    spec: SemanticSpec,
    result: dict[str, Any],
) -> dict[str, Any]:
    context = annotation_context(spec)
    criteria = f"{spec.inclusion} {spec.exclusion}".strip()
    return {
        "query_id": spec.spec_id,
        "pair_id": spec.pair_id,
        "query": spec.query,
        "category": "semantic",
        "answerable": True,
        "language": "id",
        "corpus_version": CORPUS_VERSION,
        "relevance_criteria": criteria,
        "annotation": {
            "method": "llm_annotation",
            "inclusion_criteria": spec.inclusion,
            "exclusion_criteria": spec.exclusion,
            "mechanics": context["mechanics"],
            "operational_limits": context["operational_limits"],
            "model": result.get("model"),
            "temperature": result.get("temperature"),
            "prompt_version": result.get("prompt_version"),
            "batch_size": result.get("batch_size"),
            "assessed_cards": result.get("assessed_cards"),
            "positive": result.get("positive"),
            "negative": result.get("negative"),
            "batches": result.get("batches"),
            "cached_batches": result.get("cached_batches"),
            "negative_audit_size": result.get("negative_audit_size", 0),
        },
        "silver_labels": result["labels"],
        "query_status": "annotated",
        "verification": {"status": "unverified", "reviewed": 0},
        "split": spec.split,
    }


def constraint_codes(constraint: dict[str, Any], corpus: Corpus) -> set[str]:
    return {
        str(card.get("cardCode"))
        for card in corpus.filter_cards(constraint)
        if card.get("cardCode")
    }


def derive_mixed_labels(
    semantic_labels: list[dict[str, Any]],
    constraint: dict[str, Any],
    corpus: Corpus,
    *,
    mixed_id: str,
    semantic_id: str | None = None,
) -> list[dict[str, Any]]:
    allowed = constraint_codes(constraint, corpus)
    rows: list[dict[str, Any]] = []
    for item in semantic_labels:
        code = str(item.get("card_code") or "")
        if code not in allowed:
            continue
        rows.append(
            label(
                code,
                method="structured_and_llm",
                evidence={
                    "hard_filters": constraint,
                    "semantic_pair": semantic_id or item.get("evidence", {}).get("semantic_pair"),
                    "reason": (item.get("evidence") or {}).get("reason", ""),
                },
                confidence=(item.get("confidence") or "medium"),
            )
        )
    if not rows:
        raise EmptyMixedError(
            f"{mixed_id}: irisan semantic dan hard constraint kosong ({constraint})"
        )
    return rows


def mixed_record(
    semantic: dict[str, Any],
    spec: SemanticSpec,
    constraint: dict[str, Any],
    corpus: Corpus,
) -> dict[str, Any]:
    mixed_id = f"MIX{int(spec.spec_id[3:]):02d}"
    if mixed_id not in MIXED_CONSTRAINTS:
        raise KeyError(f"constraint tidak ditemukan: {mixed_id}")
    labels = derive_mixed_labels(
        semantic.get("silver_labels") or [],
        constraint,
        corpus,
        mixed_id=mixed_id,
        semantic_id=spec.spec_id,
    )
    description = constraint_description(constraint)
    criteria = (
        f"{semantic.get('relevance_criteria', '').strip()} "
        f"Kartu juga harus memenuhi filter {description}."
    ).strip()
    return {
        "query_id": mixed_id,
        "pair_id": spec.pair_id,
        "query": mixed_query_text(semantic["query"], constraint),
        "category": "mixed",
        "answerable": True,
        "language": "id",
        "corpus_version": CORPUS_VERSION,
        "relevance_criteria": criteria,
        "annotation": {
            "method": "structured_and_llm",
            "semantic_pair": spec.spec_id,
            "hard_filters": constraint,
            "derivation": "intersection(semantic_relevant, hard_constraint)",
            "semantic_positive": len(semantic.get("silver_labels") or []),
            "constraint_cards": len(constraint_codes(constraint, corpus)),
            "intersection": len(labels),
        },
        "silver_labels": labels,
        "query_status": "annotated",
        "verification": {"status": "unverified", "reviewed": 0},
        "split": spec.split,
    }


def assemble_records(
    objective: list[dict[str, Any]],
    semantic_records: list[dict[str, Any]],
    corpus: Corpus,
) -> list[dict[str, Any]]:
    semantic_by_id = {record["query_id"]: record for record in semantic_records}
    mixed_records = [
        mixed_record(
            semantic_by_id[spec.spec_id],
            spec,
            MIXED_CONSTRAINTS[f"MIX{index + 1:02d}"],
            corpus,
        )
        for index, spec in enumerate(SEMANTIC_SPECS)
    ]
    order = {category: index for index, category in enumerate(CATEGORIES)}
    records = [
        copy.deepcopy(record) for record in [*objective, *semantic_records, *mixed_records]
    ]
    if len(records) != 120:
        raise ValueError(f"jumlah record {len(records)}, seharusnya 120")
    return sorted(records, key=lambda record: (order[record["category"]], record["query_id"]))


def validate_v05(
    records: list[dict[str, Any]],
    corpus: Corpus,
    *,
    objective_reference: list[dict[str, Any]] | None = None,
    expected_per_category: int = 20,
) -> tuple[list[str], list[str]]:
    errors, warnings = validate_dataset(
        records, corpus, expected_per_category=expected_per_category
    )
    by_id = {record["query_id"]: record for record in records}
    by_category: dict[str, list[dict[str, Any]]] = {category: [] for category in CATEGORIES}
    for record in records:
        by_category.setdefault(str(record.get("category")), []).append(record)

    for category, rows in by_category.items():
        if len(rows) != expected_per_category:
            errors.append(f"{category}: {len(rows)} query, seharusnya {expected_per_category}")
        splits = Counter(record.get("split") for record in rows)
        expected_eval = expected_per_category - 14
        if splits.get("development") != 14 or splits.get("evaluation") != expected_eval:
            errors.append(f"{category}: split {dict(splits)}, seharusnya 14/6")

    reference = objective_reference or []
    for record in reference:
        current = by_id.get(record["query_id"])
        if current != record:
            errors.append(f"query objektif berubah: {record['query_id']}")

    pairs: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.get("category") not in {"semantic", "mixed"}:
            continue
        pair_id = record.get("pair_id")
        if not pair_id:
            errors.append(f"{record.get('query_id')}: pair_id kosong")
            continue
        pairs.setdefault(str(pair_id), []).append(record)

    if len(pairs) != 20:
        errors.append(f"jumlah pasangan {len(pairs)}, seharusnya 20")
    for pair_id, rows in sorted(pairs.items()):
        if len(rows) != 2:
            errors.append(f"{pair_id}: {len(rows)} query, seharusnya 2")
            continue
        categories = sorted(record.get("category") for record in rows)
        if categories != ["mixed", "semantic"]:
            errors.append(f"{pair_id}: kategori {categories}")
        splits = {record.get("split") for record in rows}
        if len(splits) != 1:
            errors.append(f"{pair_id}: split berbeda {splits}")
        semantic = next(record for record in rows if record.get("category") == "semantic")
        mixed = next(record for record in rows if record.get("category") == "mixed")
        index = int(semantic["query_id"][3:])
        expected_mixed = f"MIX{index:02d}"
        spec = SEMANTIC_SPECS[index - 1]
        if mixed["query_id"] != expected_mixed:
            errors.append(f"{pair_id}: pasangan {semantic['query_id']} -> {mixed['query_id']}")
        if mixed_pair_id(mixed["query_id"]) != pair_id:
            errors.append(f"{mixed['query_id']}: pair_id tidak cocok")
        if semantic["query"] != spec.query:
            errors.append(f"{semantic['query_id']}: query berbeda dari spesifikasi")
        if semantic["annotation"].get("inclusion_criteria") != spec.inclusion:
            errors.append(f"{semantic['query_id']}: inclusion berbeda dari spesifikasi")
        if semantic["annotation"].get("exclusion_criteria") != spec.exclusion:
            errors.append(f"{semantic['query_id']}: exclusion berbeda dari spesifikasi")
        if semantic.get("split") != spec.split or mixed.get("split") != spec.split:
            errors.append(f"{pair_id}: split berbeda dari spesifikasi")

        annotation = semantic.get("annotation") or {}
        assessed = annotation.get("assessed_cards")
        positive = annotation.get("positive")
        negative = annotation.get("negative")
        if assessed != len(corpus.cards):
            errors.append(
                f"{semantic['query_id']}: assessed_cards {assessed}, seharusnya {len(corpus.cards)}"
            )
        if positive is not None and negative is not None and assessed != positive + negative:
            errors.append(f"{semantic['query_id']}: positive+negative != assessed_cards")
        corrections = annotation.get("corrections")
        if corrections:
            if corrections.get("positive_after") != len(semantic.get("silver_labels") or []):
                errors.append(f"{semantic['query_id']}: positive_after tidak cocok")
            if (
                corrections.get("negative_after") is not None
                and assessed is not None
                and corrections["positive_after"] + corrections["negative_after"] != assessed
            ):
                errors.append(f"{semantic['query_id']}: positive_after+negative_after != assessed_cards")
        if not semantic.get("silver_labels"):
            errors.append(f"{semantic['query_id']}: tidak ada label positif")
        for item in semantic.get("silver_labels") or []:
            if not (item.get("evidence") or {}).get("reason"):
                errors.append(
                    f"{semantic['query_id']}: label tanpa alasan {item.get('card_code')}"
                )

        constraint = (mixed.get("annotation") or {}).get("hard_filters")
        if not constraint:
            errors.append(f"{mixed['query_id']}: hard_filters kosong")
            continue
        if constraint != MIXED_CONSTRAINTS.get(mixed["query_id"]):
            errors.append(f"{mixed['query_id']}: hard_filters berbeda dari spesifikasi")
        if mixed["query"] != mixed_query_text(spec.query, constraint):
            errors.append(f"{mixed['query_id']}: query mixed berbeda dari template")
        allowed = constraint_codes(constraint, corpus)
        semantic_codes = {
            str(item.get("card_code"))
            for item in semantic.get("silver_labels") or []
        }
        expected = semantic_codes & allowed
        actual = {
            str(item.get("card_code"))
            for item in mixed.get("silver_labels") or []
        }
        if expected != actual:
            errors.append(
                f"{mixed['query_id']}: irisan tidak tepat "
                f"(hilang {sorted(expected - actual)[:5]}, "
                f"lebih {sorted(actual - expected)[:5]})"
            )
        if not actual:
            errors.append(f"{mixed['query_id']}: qrels kosong")

    for record in records:
        for field in FORBIDDEN_TOP_LEVEL:
            if field in record:
                errors.append(f"{record.get('query_id')}: field terlarang {field}")
    return errors, warnings


def write_records(records: list[dict[str, Any]], path: Path | str = V05_QUERIES) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    return target


def analysis(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_category = Counter(record["category"] for record in records)
    splits = Counter(record["split"] for record in records)
    labels = sum(len(record.get("silver_labels") or []) for record in records)
    return {
        "total": len(records),
        "by_category": dict(by_category),
        "by_split": dict(splits),
        "labels": labels,
        "pairs": len(
            {
                record.get("pair_id")
                for record in records
                if record.get("category") in {"semantic", "mixed"}
            }
        ),
    }
