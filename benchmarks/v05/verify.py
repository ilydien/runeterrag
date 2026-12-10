"""Review manusia untuk anotasi v0.5."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

from benchmarks.v04.schema import label
from benchmarks.v05.specs import SEMANTIC_SPECS

SPECS_BY_ID = {spec.spec_id: spec for spec in SEMANTIC_SPECS}


def _read_audit(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        code = str(row.get("card_code") or "")
        if code:
            rows[code] = {
                "r": int(row.get("r") or 0),
                "reason": str(row.get("reason") or ""),
            }
    return rows


def _sample(row: dict[str, Any], card: dict[str, Any], *, audit_cue: bool) -> dict[str, Any]:
    return {
        "card_code": row.get("card_code"),
        "name": card.get("name"),
        "text": card.get("descriptionRaw") or "",
        "level_up": card.get("levelupDescriptionRaw") or "",
        "reason": row.get("reason") or "",
        "audit_cue": audit_cue,
    }


def review_queue(
    records: list[dict[str, Any]],
    corpus: Any,
    *,
    audit_dir: Path | str | None = None,
    positives: int = 3,
    negatives: int = 3,
    seed: int = 13,
) -> list[dict[str, Any]]:
    """Sampel review dari judgment yang sudah ada. Tidak memanggil LLM."""
    rng = random.Random(seed)
    audit_root = Path(audit_dir) if audit_dir is not None else None
    rows: list[dict[str, Any]] = []
    for record in records:
        if record.get("category") != "semantic":
            continue
        query_id = str(record.get("query_id") or "")
        spec = SPECS_BY_ID.get(query_id)
        if spec is None:
            continue
        judgments = (
            _read_audit(audit_root / f"{query_id}_judgments.jsonl")
            if audit_root is not None
            else {}
        )
        if not judgments:
            judgments = {
                str(item.get("card_code")): {
                    "r": 1,
                    "reason": (item.get("evidence") or {}).get("reason") or "",
                }
                for item in record.get("silver_labels") or []
            }

        positive_rows = [
            {"card_code": code, **value}
            for code, value in judgments.items()
            if value.get("r") == 1
        ]
        negative_rows = [
            {"card_code": code, **value}
            for code, value in judgments.items()
            if value.get("r") == 0
        ]

        def is_cue(row: dict[str, Any]) -> bool:
            card = corpus.by_code.get(str(row.get("card_code") or ""), {})
            text = (
                (card.get("descriptionRaw") or "")
                + " "
                + (card.get("levelupDescriptionRaw") or "")
            ).lower()
            return any(cue in text for cue in spec.audit_cues)

        negative_rows.sort(key=lambda row: (0 if is_cue(row) else 1, row["card_code"]))
        chosen_negative = negative_rows[: max(0, int(negatives))]
        if len(positive_rows) > max(0, int(positives)):
            chosen_positive = rng.sample(positive_rows, max(0, int(positives)))
        else:
            chosen_positive = positive_rows

        def build(chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
            result = []
            for row in chosen:
                card = corpus.by_code.get(str(row["card_code"]), {})
                result.append(_sample(row, card, audit_cue=is_cue(row)))
            return result

        rows.append(
            {
                "query_id": query_id,
                "pair_id": record.get("pair_id"),
                "query": record["query"],
                "inclusion_criteria": (record.get("annotation") or {}).get(
                    "inclusion_criteria"
                ),
                "exclusion_criteria": (record.get("annotation") or {}).get(
                    "exclusion_criteria"
                ),
                "verification_status": (record.get("verification") or {}).get(
                    "status", "unverified"
                ),
                "positive": (record.get("annotation") or {}).get("positive"),
                "negative": (record.get("annotation") or {}).get("negative"),
                "sample_positive": build(chosen_positive),
                "sample_negative": build(chosen_negative),
            }
        )
    return rows


def apply_corrections(
    records: list[dict[str, Any]],
    corrections: dict[str, dict[str, list[str]]],
) -> list[dict[str, Any]]:
    """Terapkan koreksi manusia dan simpan statistik asli terpisah."""
    result = copy.deepcopy(records)
    by_id = {record["query_id"]: record for record in result}
    for query_id, change in corrections.items():
        record = by_id.get(query_id)
        if record is None:
            raise KeyError(f"query tidak ditemukan: {query_id}")
        current = {
            str(item.get("card_code")): item for item in record.get("silver_labels") or []
        }
        added = [str(code) for code in change.get("add") or []]
        removed = [str(code) for code in change.get("remove") or []]
        for code in removed:
            current.pop(code, None)
        for code in added:
            if code not in current:
                current[code] = label(
                    code,
                    method="human_correction",
                    evidence={"reason": "human correction"},
                    confidence="high",
                )
        record["silver_labels"] = [current[code] for code in sorted(current)]
        annotation = record.setdefault("annotation", {})
        assessed = annotation.get("assessed_cards")
        positive_after = len(record["silver_labels"])
        negative_after = (
            int(assessed) - positive_after if assessed is not None else None
        )
        annotation["corrections"] = {
            "added": len(added),
            "removed": len(removed),
            "reviewed": len(added) + len(removed),
            "positive_after": positive_after,
            "negative_after": negative_after,
        }
        verification = record.setdefault("verification", {})
        verification["status"] = "partial"
        verification["reviewed"] = len(added) + len(removed)
    return result
