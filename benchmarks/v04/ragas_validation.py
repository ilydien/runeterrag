"""Validasi output RAGAS v2 sebelum skor dihitung."""

from __future__ import annotations

import math
import numbers
import re
from typing import Any

_WS_RE = re.compile(r"\s+")


def normalize_statement(value: str) -> str:
    return _WS_RE.sub(" ", str(value or "")).strip()


def validate_nli_output(
    output: Any,
    statements: list[str],
) -> list[str]:
    """Pastikan setiap statement mendapat tepat satu judgment yang valid."""
    errors: list[str] = []
    judgments = list(getattr(output, "statements", []) or [])
    expected = len(statements)
    if len(judgments) != expected:
        errors.append(
            f"jumlah judgment {len(judgments)} != jumlah statement {expected}"
        )

    seen: set[int] = set()
    for judgment in judgments:
        index = getattr(judgment, "i", None)
        if not isinstance(index, int) or isinstance(index, bool):
            errors.append(f"indeks bukan integer: {index!r}")
            continue
        if index < 0 or index >= expected:
            errors.append(f"indeks di luar rentang: {index}")
        if index in seen:
            errors.append(f"indeks duplikat: {index}")
        seen.add(index)

        original = statements[index] if 0 <= index < expected else None
        if original is not None and normalize_statement(
            getattr(judgment, "statement", "")
        ) != normalize_statement(original):
            errors.append(f"statement[{index}] tidak sama dengan aslinya")

        verdict = getattr(judgment, "verdict", None)
        if (
            not isinstance(verdict, int)
            or isinstance(verdict, bool)
            or verdict not in (0, 1)
        ):
            errors.append(f"verdict[{index}] bukan integer 0/1: {verdict!r}")

        reason = str(getattr(judgment, "reason", "") or "").strip()
        if not reason:
            errors.append(f"reason[{index}] kosong")

    missing = set(range(expected)) - seen
    if missing:
        errors.append(f"indeks tidak dinilai: {sorted(missing)}")
    return errors


def validate_relevance_outputs(outputs: list[Any], strictness: int) -> list[str]:
    errors: list[str] = []
    if len(outputs) != strictness:
        errors.append(
            f"jumlah generated question {len(outputs)} != strictness {strictness}"
        )
    for index, output in enumerate(outputs):
        question = str(getattr(output, "question", "") or "").strip()
        if not question:
            errors.append(f"generated question[{index}] kosong")
        noncommittal = getattr(output, "noncommittal", None)
        if (
            not isinstance(noncommittal, int)
            or isinstance(noncommittal, bool)
            or noncommittal not in (0, 1)
        ):
            errors.append(
                f"noncommittal[{index}] bukan integer 0/1: {noncommittal!r}"
            )
    return errors


def is_missing(value: Any) -> bool:
    return value is None or (
        isinstance(value, float) and (math.isnan(value) or math.isinf(value))
    )


def json_number(value: Any) -> Any:
    if is_missing(value):
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    return value
