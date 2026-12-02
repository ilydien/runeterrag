"""Metrik retrieval untuk benchmark RuneTerraG."""

from __future__ import annotations

import math
from collections.abc import Iterable


def recall_at_k(retrieved: Iterable[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(list(retrieved)[:k]) & relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: Iterable[str], relevant: set[str], k: int) -> float:
    """Precision@k standar: hit dibagi k, bukan dibagi jumlah item kembali.

    Pembagi harus k agar sistem yang hanya mengembalikan 1 kartu tidak otomatis
    mendapat 1.0. Angka precision_returned dipakai untuk melihat efek jumlah
    item yang benar-benar dikembalikan.
    """
    items = list(retrieved)[:k]
    if k <= 0:
        return 0.0
    hits = len(set(items) & relevant)
    return hits / k


def precision_returned(retrieved: Iterable[str], relevant: set[str], k: int) -> float:
    """Precision relatif terhadap jumlah item yang benar-benar dikembalikan."""
    items = list(retrieved)[:k]
    if not items:
        return 0.0
    hits = len(set(items) & relevant)
    return hits / len(items)


def mrr(retrieved: Iterable[str], relevant: set[str]) -> float:
    for rank, code in enumerate(retrieved, start=1):
        if code in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Iterable[str], relevant: set[str], k: int) -> float:
    items = list(retrieved)[:k]
    dcg = 0.0
    for index, code in enumerate(items, start=1):
        if code in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def evidence_recall(context: Iterable[str], required: set[str]) -> float:
    """Proporsi bukti yang diwajibkan dan ditemukan di dalam konteks."""
    if not required:
        return 1.0
    present = set(context)
    return len(required & present) / len(required)


def evidence_precision(context: Iterable[str], required: set[str]) -> float:
    """Proporsi kartu di konteks yang termasuk bukti yang diwajibkan."""
    items = set(context)
    if not items:
        return 0.0
    if not required:
        return 0.0
    return len(items & required) / len(items)


def evidence_completeness(context: Iterable[str], required: set[str]) -> float:
    """1.0 bila seluruh bukti wajib tersedia, else 0.0."""
    if not required:
        return 1.0
    return 1.0 if required <= set(context) else 0.0


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * ratio))))
    return ordered[index]
