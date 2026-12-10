"""Pemeriksaan manusia untuk qrels v0.4.

Mekanisme sederhana: review queue, tampilan label positif dan sampel negatif,
lalu koreksi berbasis JSON. Label yang sudah diperiksa ditandai verified.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks.v04.build import ANNOTATED_PATH, DRAFT_PATH, write_records
from benchmarks.v04.schema import label


def load_records(path: Path | None = None) -> list[dict[str, Any]]:
    candidates = [path] if path else [ANNOTATED_PATH, DRAFT_PATH]
    for candidate in candidates:
        if candidate and candidate.exists():
            with candidate.open(encoding="utf-8") as handle:
                return [json.loads(line) for line in handle if line.strip()]
    return []


def review_queue(records: list[dict[str, Any]], *, limit: int | None = None) -> list[dict[str, Any]]:
    pending = [
        record
        for record in records
        if (record.get("verification") or {}).get("status") != "verified"
    ]
    if limit is not None:
        return pending[:limit]
    return pending


def format_review(record: dict[str, Any]) -> str:
    labels = record.get("silver_labels") or []
    annotation = record.get("annotation") or {}
    negative = annotation.get("negative_sample") or (annotation.get("annotation_stats") or {}).get("negative_sample") or []
    lines = [
        f"{record.get('query_id')} [{record.get('category')}] {record.get('query')}",
        f"criteria: {record.get('relevance_criteria')}",
        f"labels: {len(labels)}",
    ]
    for item in labels[:10]:
        reason = (item.get("evidence") or {}).get("reason")
        extra = f" | {reason}" if reason else ""
        lines.append(f"  + {item.get('card_code')} ({item.get('annotation_method')}){extra}")
    if negative:
        lines.append("negative sample:")
        for item in negative[:5]:
            lines.append(f"  - {item.get('card_code')} | {item.get('reason')}")
    lines.append(f"status: {(record.get('verification') or {}).get('status')}")
    return "\n".join(lines)


def apply_corrections(
    records: list[dict[str, Any]],
    corrections: list[dict[str, Any]],
    *,
    reviewer: str,
    note: str = "",
) -> list[dict[str, Any]]:
    by_id = {str(record.get("query_id")): record for record in records}
    for correction in corrections:
        query_id = str(correction.get("query_id") or "")
        record = by_id.get(query_id)
        if record is None:
            raise ValueError(f"query_id tidak dikenal: {query_id}")
        add_codes = [str(code) for code in correction.get("add_codes") or []]
        remove_codes = {str(code) for code in correction.get("remove_codes") or []}
        existing = {
            str(item.get("card_code")): item
            for item in (record.get("silver_labels") or [])
            if item.get("card_code")
        }
        for code in remove_codes:
            existing.pop(code, None)
        for code in add_codes:
            if code not in existing:
                existing[code] = label(
                    code,
                    method="human_correction",
                    evidence={"reviewer": reviewer, "note": note or correction.get("note", "")},
                    confidence="high",
                    judgment_status="verified",
                )
        record["silver_labels"] = [existing[code] for code in sorted(existing)]
        if correction.get("query"):
            record["query"] = str(correction["query"])
        if correction.get("relevance_criteria"):
            record["relevance_criteria"] = str(correction["relevance_criteria"])
        record["query_status"] = "verified"
        record["verification"] = {
            "status": "verified",
            "reviewer": reviewer,
            "notes": [note or correction.get("note", "")],
        }
    return records
