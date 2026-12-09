"""Provider kandidat graph: gold filter, regex, atau text-to-Cypher.

Provider ini adalah satu-satunya lapisan yang tahu dari mana filter/Cypher
berasal. Hybrid dan mode demo cukup meminta daftar kartu kandidat.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from src.common import config
from src.graph import queries
from src.retrieval.cypher_cache import CypherCache
from src.retrieval.cypher_llm import (
    CypherLLMError,
    CypherQuery,
    CypherSearchResult,
    enabled as llm_enabled,
    execute_cypher,
    run_text_to_cypher,
)
from src.retrieval.intent import parse_query_filters

logger = logging.getLogger(__name__)


@dataclass
class GraphResult:
    cards: list[dict[str, Any]]
    provider: str
    filters: dict[str, Any] = field(default_factory=dict)
    cypher: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    latency_ms: float = 0.0
    used_fallback: bool = False
    error: str | None = None
    action: str = "query"
    intent: str = "semantic"
    preserve_order: bool = False

    def meta(self) -> dict[str, Any]:
        return {
            "graph_provider": self.provider,
            "cypher": self.cypher,
            "cypher_params": self.params,
            "cypher_filters": self.filters,
            "cypher_attempts": self.attempts,
            "cypher_latency_ms": round(self.latency_ms, 3),
            "cypher_used_fallback": self.used_fallback,
            "cypher_error": self.error,
            "cypher_action": self.action,
            "cypher_intent": self.intent,
            "cypher_preserve_order": self.preserve_order,
        }


def _rank(cards: list[dict[str, Any]], query: str, preserve_order: bool) -> list[dict[str, Any]]:
    if preserve_order:
        return cards
    from src.retrieval.hybrid import rank_graph_cards

    return rank_graph_cards(cards, query)


class GraphProvider:
    name = "base"

    def __init__(self) -> None:
        self.last_result: GraphResult | None = None

    def search(
        self,
        driver: Any,
        query: str,
        filters: dict[str, Any] | None = None,
        *,
        limit: int = 30,
    ) -> GraphResult:
        raise NotImplementedError

    def _finish(self, result: GraphResult) -> GraphResult:
        self.last_result = result
        return result


class RegexGraphProvider(GraphProvider):
    name = "regex"

    def search(
        self,
        driver: Any,
        query: str,
        filters: dict[str, Any] | None = None,
        *,
        limit: int = 30,
    ) -> GraphResult:
        started = time.perf_counter()
        effective = {**parse_query_filters(query), **(filters or {})}
        graph_filters = dict(effective) if effective else {"text": query}
        cards = queries.search(driver, graph_filters, limit=max(1, int(limit)))
        cards = _rank(cards, query, preserve_order=False)
        return self._finish(
            GraphResult(
                cards=cards,
                provider=self.name,
                filters=effective,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )


class GoldGraphProvider(GraphProvider):
    name = "gold"

    def search(
        self,
        driver: Any,
        query: str,
        filters: dict[str, Any] | None = None,
        *,
        limit: int = 30,
    ) -> GraphResult:
        started = time.perf_counter()
        effective = dict(filters or {})
        graph_filters = dict(effective) if effective else {"text": query}
        cards = queries.search(driver, graph_filters, limit=max(1, int(limit)))
        cards = _rank(cards, query, preserve_order=False)
        return self._finish(
            GraphResult(
                cards=cards,
                provider=self.name,
                filters=effective,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )


class LLMGraphProvider(GraphProvider):
    name = "llm"

    def __init__(self, cache: CypherCache | None = None) -> None:
        super().__init__()
        self.cache = cache or CypherCache()

    def _fallback(
        self,
        driver: Any,
        query: str,
        filters: dict[str, Any] | None,
        limit: int,
        *,
        error: str,
        generated: CypherQuery | None = None,
        started: float | None = None,
        attempts: int = 0,
    ) -> GraphResult:
        logger.warning("Text-to-Cypher gagal, fallback regex: %s", error)
        fallback = RegexGraphProvider().search(
            driver, query, filters, limit=limit
        )
        latency = (
            (time.perf_counter() - started) * 1000 if started is not None else 0.0
        )
        return self._finish(
            GraphResult(
                cards=fallback.cards,
                provider=self.name,
                filters=fallback.filters,
                cypher=generated.cypher if generated else None,
                params=generated.params if generated else {},
                attempts=attempts,
                latency_ms=latency,
                used_fallback=True,
                error=error,
                action=generated.action if generated else "fallback",
                intent=generated.intent if generated else "semantic",
                preserve_order=generated.preserve_order if generated else False,
            )
        )

    def search(
        self,
        driver: Any,
        query: str,
        filters: dict[str, Any] | None = None,
        *,
        limit: int = 30,
    ) -> GraphResult:
        started = time.perf_counter()
        if not llm_enabled():
            return self._fallback(
                driver,
                query,
                filters,
                limit,
                error="LLM text-to-Cypher belum dikonfigurasi",
                started=started,
            )

        cached = self.cache.get(query, filters)
        generated: CypherQuery | None = cached
        attempts = 0
        try:
            if cached is not None:
                attempts = 1
                cards = execute_cypher(driver, cached, top_k=limit)
                result = CypherSearchResult(
                    cards=cards,
                    generated=cached,
                    attempts=attempts,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
            else:
                result = run_text_to_cypher(
                    driver,
                    query,
                    filters,
                    top_k=limit,
                )
                generated = result.generated
                attempts = result.attempts
                if generated.action in {"query", "fallback", "refuse"}:
                    self.cache.put(query, generated, filters)
        except CypherLLMError as exc:
            return self._fallback(
                driver,
                query,
                filters,
                limit,
                error=str(exc),
                generated=generated,
                started=started,
                attempts=attempts,
            )
        except Exception as exc:  # noqa: BLE001 - jangan matikan Graph/Hybrid
            return self._fallback(
                driver,
                query,
                filters,
                limit,
                error=f"{type(exc).__name__}: {exc}",
                generated=generated,
                started=started,
                attempts=attempts,
            )

        generated = result.generated
        if generated.action == "fallback":
            return self._fallback(
                driver,
                query,
                filters,
                limit,
                error=generated.reason or "LLM memilih fallback",
                generated=generated,
                started=started,
                attempts=attempts,
            )
        if generated.action == "refuse":
            return self._finish(
                GraphResult(
                    cards=[],
                    provider=self.name,
                    filters=generated.filters,
                    cypher=generated.cypher or None,
                    params=generated.params,
                    attempts=attempts,
                    latency_ms=result.latency_ms,
                    action=generated.action,
                    intent=generated.intent,
                    preserve_order=generated.preserve_order,
                )
            )

        cards = _rank(result.cards, query, preserve_order=generated.preserve_order)
        return self._finish(
            GraphResult(
                cards=cards,
                provider=self.name,
                filters=generated.filters,
                cypher=generated.cypher,
                params=generated.params,
                attempts=attempts,
                latency_ms=result.latency_ms,
                action=generated.action,
                intent=generated.intent,
                preserve_order=generated.preserve_order,
            )
        )


def build_provider(
    name: str,
    *,
    cache_path: str | None = None,
) -> GraphProvider:
    normalized = (name or "regex").strip().lower()
    if normalized == "gold":
        return GoldGraphProvider()
    if normalized == "regex":
        return RegexGraphProvider()
    if normalized == "llm":
        path = cache_path or config.CYPHER_LLM_CACHE_PATH or None
        return LLMGraphProvider(CypherCache(path))
    raise ValueError(f"graph provider tidak dikenal: {name}")


@lru_cache(maxsize=1)
def get_default_provider() -> GraphProvider:
    return build_provider(config.CYPHER_PROVIDER)
