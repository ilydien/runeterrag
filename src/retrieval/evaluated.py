"""Retriever yang sama dengan konfigurasi evaluasi v0.5.

API memakai modul ini agar mode Vector, Graph, dan Hybrid di UI menjalankan
algoritma yang sama dengan benchmark: vector top-k, text-to-Cypher graph,
dan RRF hybrid.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

MODES = ("vector", "graph", "hybrid")
MODE_LABELS = {"vector": "Vector", "graph": "Graph", "hybrid": "Hybrid"}


def card_code(item: dict[str, Any]) -> str:
    return str(item.get("card_code") or item.get("cardCode") or "")


def rrf_fuse(ranked_lists: list[list[str]], *, k: int = 60) -> list[str]:
    """Gabungkan ranking dengan Reciprocal Rank Fusion."""
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        seen: set[str] = set()
        for rank, code in enumerate(ranked, start=1):
            if not code or code in seen:
                continue
            seen.add(code)
            scores[code] += 1.0 / (k + rank)
    return [code for code, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))]


@dataclass
class RetrievalResult:
    mode: str
    codes: list[str]
    cards: list[dict[str, Any]]
    ranked: dict[str, list[str]]
    latency_ms: dict[str, float]
    graph_meta: dict[str, Any]

    def meta(self) -> dict[str, Any]:
        return {
            "retrieval_mode": self.mode,
            "retrieved_card_codes": self.codes,
            "retrieved_count": len(self.codes),
            "latency_ms": self.latency_ms,
            "graph": self.graph_meta,
        }


class EvaluatedRetriever:
    """Vector/graph/hybrid di atas satu driver Neo4j dan satu client Qdrant."""

    def __init__(
        self,
        *,
        driver: Any,
        qdrant: Any,
        provider: Any,
        top_k: int = 10,
        pool: int = 30,
        rrf_k: int = 60,
        strict_cypher: bool = True,
    ) -> None:
        self.driver = driver
        self.qdrant = qdrant
        self.provider = provider
        self.top_k = int(top_k)
        self.pool = int(pool)
        self.rrf_k = int(rrf_k)
        self.strict_cypher = bool(strict_cypher)

    def graph_candidates(self, text: str) -> tuple[list[str], dict[str, Any]]:
        started = time.perf_counter()
        result = self.provider.search(self.driver, text, {}, limit=self.pool)
        codes = [code for code in (card_code(card) for card in result.cards) if code]
        strict_failed = bool(self.strict_cypher and result.used_fallback)
        if strict_failed:
            codes = []
        meta = result.meta()
        meta.update(
            {
                "strict_failed": strict_failed,
                "candidate_count": len(codes),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            }
        )
        return codes[: self.pool], meta

    def vector_candidates(self, text: str) -> list[str]:
        from src.vector.search import vector_search

        rows = vector_search(text, filters=None, top_k=self.pool, client=self.qdrant)
        codes = [code for code in (card_code(row) for row in rows) if code]
        return codes[: self.pool]

    def run(
        self, query: str | dict[str, Any]
    ) -> tuple[dict[str, list[str]], dict[str, float], dict[str, Any]]:
        text = str(query["query"]) if isinstance(query, dict) else str(query)
        graph, graph_meta = self.graph_candidates(text)

        started = time.perf_counter()
        vector = self.vector_candidates(text)
        vector_ms = round((time.perf_counter() - started) * 1000, 3)

        started = time.perf_counter()
        hybrid = rrf_fuse([graph, vector], k=self.rrf_k)[: self.top_k]
        fusion_ms = round((time.perf_counter() - started) * 1000, 3)

        ranked = {
            "vector": vector[: self.top_k],
            "graph": graph[: self.top_k],
            "hybrid": hybrid,
        }
        latency = {
            "vector": vector_ms,
            "graph": float(graph_meta["elapsed_ms"]),
            "hybrid": round(
                float(graph_meta["elapsed_ms"]) + vector_ms + fusion_ms, 3
            ),
        }
        return ranked, latency, graph_meta

    def retrieve(self, text: str, mode: str) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode retrieval tidak dikenal: {mode}")
        # Jangan panggil retriever yang tidak dipilih oleh pengguna; ranking
        # tetap sama dengan evaluasi, hanya latency yang lebih relevan.
        if mode == "vector":
            started = time.perf_counter()
            codes = self.vector_candidates(text)[: self.top_k]
            latency = {
                "vector": round((time.perf_counter() - started) * 1000, 3),
                "graph": 0.0,
                "hybrid": 0.0,
            }
            graph_meta = {}
            ranked = {"vector": codes, "graph": [], "hybrid": []}
        elif mode == "graph":
            codes, graph_meta = self.graph_candidates(text)
            codes = codes[: self.top_k]
            latency = {
                "vector": 0.0,
                "graph": float(graph_meta["elapsed_ms"]),
                "hybrid": float(graph_meta["elapsed_ms"]),
            }
            ranked = {"vector": [], "graph": codes, "hybrid": []}
        else:
            ranked, latency, graph_meta = self.run(text)
            codes = list(ranked[mode])

        from src.generation.cards import cards_by_code

        by_code = cards_by_code()
        cards = [by_code[code] for code in codes if code in by_code]
        return RetrievalResult(
            mode=mode,
            codes=codes,
            cards=cards,
            ranked=ranked,
            latency_ms=latency,
            graph_meta=graph_meta,
        )
