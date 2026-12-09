"""Kontrak data benchmark retrieval v0.4."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

CATEGORIES = (
    "entity_lookup",
    "structured_filter",
    "relational",
    "multi_hop",
    "semantic",
    "mixed",
)
CATEGORY_COUNT = 20
TOTAL_QUERIES = len(CATEGORIES) * CATEGORY_COUNT

FORBIDDEN_TOP_LEVEL = ("filters", "reference_filters", "required_evidence")
VALID_METHODS = {
    "deterministic_rule",
    "markup_reference",
    "associated_role",
    "llm_annotation",
    "structured_and_llm",
    "human_correction",
}
VALID_STATUS = {"generated", "inspected", "annotated", "verified"}
VALID_VERIFICATION = {"unverified", "partial", "verified"}


def normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def token_set(text: str) -> set[str]:
    return {token for token in normalize_query(text).split() if len(token) > 1}


def jaccard(left: str, right: str) -> float:
    a, b = token_set(left), token_set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def label(
    card_code: str,
    *,
    method: str,
    evidence: dict[str, Any] | None = None,
    confidence: str = "high",
    judgment_status: str = "judged",
) -> dict[str, Any]:
    return {
        "card_code": card_code,
        "relevance": 1,
        "evidence": evidence or {},
        "annotation_method": method,
        "confidence": confidence,
        "judgment_status": judgment_status,
    }


def validate_record(record: dict[str, Any], corpus: Any) -> list[str]:
    errors: list[str] = []
    for key in ("query_id", "query", "category", "answerable", "relevance_criteria", "silver_labels"):
        if key not in record:
            errors.append(f"field wajib hilang: {key}")
    if errors:
        return errors

    if record["category"] not in CATEGORIES:
        errors.append(f"kategori tidak dikenal: {record['category']}")
    if not str(record["query"]).strip():
        errors.append("query kosong")
    if not str(record["relevance_criteria"]).strip():
        errors.append("relevance_criteria kosong")
    if record["answerable"] is not True:
        errors.append("semua query v0.4 harus answerable")
    for field in FORBIDDEN_TOP_LEVEL:
        if field in record:
            errors.append(f"field terlarang untuk input retriever: {field}")

    labels = record.get("silver_labels") or []
    if not isinstance(labels, list) or not labels:
        errors.append("silver_labels harus list tidak kosong")
        return errors
    seen: set[str] = set()
    for item in labels:
        code = str(item.get("card_code") or "")
        if not code:
            errors.append("label tanpa card_code")
            continue
        if code in seen:
            errors.append(f"label duplikat: {code}")
        seen.add(code)
        if code not in corpus.by_code:
            errors.append(f"card_code tidak ada di korpus: {code}")
        if item.get("relevance") != 1:
            errors.append(f"relevance harus 1 (binary): {code}")
        if item.get("annotation_method") not in VALID_METHODS:
            errors.append(f"annotation_method tidak dikenal: {code}")
        if item.get("confidence") not in {"high", "medium", "low"}:
            errors.append(f"confidence tidak dikenal: {code}")
        if item.get("judgment_status") not in {"judged", "unverified", "verified"}:
            errors.append(f"judgment_status tidak dikenal: {code}")
    return errors


def validate_dataset(
    records: list[dict[str, Any]],
    corpus: Any,
    *,
    expected_per_category: int = CATEGORY_COUNT,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    expected_total = len(CATEGORIES) * expected_per_category
    if len(records) != expected_total:
        errors.append(f"jumlah query {len(records)}, seharusnya {expected_total}")

    counts = Counter(str(record.get("category")) for record in records)
    for category in CATEGORIES:
        if counts.get(category) != expected_per_category:
            errors.append(
                f"kategori {category}: {counts.get(category, 0)} query, seharusnya {expected_per_category}"
            )

    ids: set[str] = set()
    texts: set[str] = set()
    by_category: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for record in records:
        qid = str(record.get("query_id") or "")
        if qid in ids:
            errors.append(f"query_id duplikat: {qid}")
        ids.add(qid)
        text = normalize_query(str(record.get("query") or ""))
        if text in texts:
            errors.append(f"query duplikat: {record.get('query')}")
        texts.add(text)
        errors.extend(validate_record(record, corpus))
        by_category.setdefault(str(record.get("category")), []).append(record)

    # Near-duplicate adalah peringatan, bukan error, karena entity lookup
    # memang bervariasi terutama pada nama kartu.
    for category, rows in by_category.items():
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                score = jaccard(rows[i].get("query", ""), rows[j].get("query", ""))
                if score >= 0.92:
                    warnings.append(
                        f"near-duplicate {category}: {rows[i].get('query_id')} dan "
                        f"{rows[j].get('query_id')} (Jaccard {score:.2f})"
                    )
    return errors, warnings


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    return {
        "total": len(rows),
        "by_category": dict(Counter(str(r.get("category")) for r in rows)),
        "labels": sum(len(r.get("silver_labels") or []) for r in rows),
        "answerable": sum(1 for r in rows if r.get("answerable")),
        "verified": sum(
            1
            for r in rows
            if (r.get("verification") or {}).get("status") == "verified"
        ),
    }
