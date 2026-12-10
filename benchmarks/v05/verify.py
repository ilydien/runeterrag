"""Review manusia untuk anotasi v0.5."""

from __future__ import annotations

import copy
import random
from typing import Any

from benchmarks.v04.schema import label


def review_queue(
    records: list[dict[str, Any]],
    *,
    sample_per_spec: int = 3,
    seed: int = 13,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for record in records:
        if record.get("category") != "semantic":
            continue
        labels = list(record.get("silver_labels") or [])
        sample = labels if len(labels) <= sample_per_spec else rng.sample(labels, sample_per_spec)
        rows.append(
            {
                "query_id": record["query_id"],
                "pair_id": record.get("pair_id"),
                "query": record["query"],
                "inclusion_criteria": (record.get("annotation") or {}).get(
                    "inclusion_criteria"
                ),
                "exclusion_criteria": (record.get("annotation") or {}).get(
                    "exclusion_criteria"
                ),
                "positive": len(labels),
                "negative": (record.get("annotation") or {}).get("negative"),
                "sample": [
                    {
                        "card_code": item.get("card_code"),
                        "reason": (item.get("evidence") or {}).get("reason"),
                    }
                    for item in sample
                ],
            }
        )
    return rows


def apply_corrections(
    records: list[dict[str, Any]],
    corrections: dict[str, dict[str, list[str]]],
) -> list[dict[str, Any]]:
    """Terapkan koreksi manusia: add/remove card_code per query_id."""
    result = copy.deepcopy(records)
    by_id = {record["query_id"]: record for record in result}
    for query_id, change in corrections.items():
        record = by_id.get(query_id)
        if record is None:
            raise KeyError(f"query tidak ditemukan: {query_id}")
        current = {
            str(item.get("card_code")): item for item in record.get("silver_labels") or []
        }
        for code in change.get("remove") or []:
            current.pop(str(code), None)
        for code in change.get("add") or []:
            code = str(code)
            if code not in current:
                current[code] = label(
                    code,
                    method="human_correction",
                    evidence={"reason": "human correction"},
                    confidence="high",
                )
        record["silver_labels"] = [current[code] for code in sorted(current)]
        record.setdefault("verification", {})
        record["verification"]["status"] = "partial"
        record["verification"]["reviewed"] = len(change.get("add") or []) + len(
            change.get("remove") or []
        )
    return result
