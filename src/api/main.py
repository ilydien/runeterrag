"""API skeleton RuneTerraRAG.

Endpoint graph sederhana sudah aktif agar tim bisa integrasi lebih awal:
- GET /health
- GET /cards/{card_code}
- GET /search
- GET /related/{card_code}
- GET /aggregate
- POST /query  -> hybrid graph + vector (RRF), filter via LLM (opsional)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from neo4j import GraphDatabase
from pydantic import BaseModel, Field

from src.common import config
from src.common.llm import LLMError
from src.graph import queries
from src.retrieval.answer import generate_answer
from src.retrieval.hybrid import hybrid_search
from src.retrieval.understanding import extract_plan, load_catalog
from src.vector.search import keyword_search

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    yield
    app.state.driver.close()


app = FastAPI(title="RuneTerraRAG API", version="0.1.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    filters: dict[str, Any] | None = None
    use_llm: bool = True
    answer: bool = True


def _resolve_definition(query: str, plan) -> dict[str, Any] | None:
    """Ambil definisi keyword/vocab dari catalog; fallback ke vector keyword."""
    catalog = load_catalog()
    entity = next(
        (
            item
            for item in plan.entities
            if item.get("kind") in {"keyword", "vocab"}
        ),
        None,
    )
    if entity:
        series = catalog["keywords"] if entity["kind"] == "keyword" else catalog["vocab"]
        return {
            "kind": entity["kind"],
            "name": entity["name"],
            "description": series.get(entity["name"], ""),
        }

    try:
        hits = keyword_search(query, top_k=1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Keyword search gagal: %s", exc)
        return None
    if hits:
        return {
            "kind": "keyword",
            "name": hits[0]["name"],
            "description": hits[0]["description"],
        }
    return None


def _maybe_answer(
    payload: QueryRequest,
    plan,
    results: list[dict[str, Any]],
    *,
    definition: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not payload.answer or not (results or definition):
        return None
    if not (config.LLM_API_KEY and config.LLM_MODEL):
        return None
    try:
        return generate_answer(
            payload.query,
            results,
            definition=definition,
            assumptions=plan.assumptions if plan else [],
        )
    except LLMError as exc:
        logger.warning("Answer generation dilewati: %s", exc)
        return None


def _sources(
    results: list[dict[str, Any]], used: list[str]
) -> list[dict[str, Any]]:
    return [
        {"card_code": card["card_code"], "name": card.get("name")}
        for card in results
        if card.get("card_code") in used
    ]


@app.get("/health")
def health(request: Request):
    driver = request.app.state.driver
    try:
        driver.verify_connectivity()
        return {"status": "ok", "neo4j": "up"}
    except Exception as exc:  # noqa: BLE001 - ingin tampilkan pesan asli
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "neo4j": str(exc)},
        )


@app.get("/cards/{card_code}")
def get_card(card_code: str, request: Request):
    try:
        result = queries.detail(request.app.state.driver, card_code)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc
    if not result.get("card"):
        raise HTTPException(status_code=404, detail="Card not found")
    return result


@app.get("/search")
def search_cards(
    request: Request,
    type: str | None = None,
    region: str | None = None,
    keyword: str | None = None,
    set: str | None = None,
    rarity: str | None = None,
    max_cost: int | None = Query(default=None, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
):
    filters = {
        key: value
        for key, value in {
            "type": type,
            "region": region,
            "keyword": keyword,
            "set": set,
            "rarity": rarity,
            "max_cost": max_cost,
        }.items()
        if value is not None
    }
    try:
        return {
            "filters": filters,
            "results": queries.search(
                request.app.state.driver, filters, limit=limit
            ),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc


@app.get("/related/{card_code}")
def related_cards(
    card_code: str,
    request: Request,
    rel_types: str | None = None,
    depth: int = Query(default=1, ge=1, le=3),
    limit: int = Query(default=20, ge=1, le=100),
):
    rels = [item.strip() for item in rel_types.split(",")] if rel_types else None
    try:
        return {
            "card_code": card_code,
            "results": queries.related(
                request.app.state.driver,
                card_code,
                rel_types=rels,
                depth=depth,
                limit=limit,
            ),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc


@app.get("/aggregate")
def aggregate_cards(
    request: Request,
    group_by: str = Query(..., description="type/set/rarity/cost/region/keyword/subtype/format"),
    limit: int = Query(default=100, ge=1, le=500),
):
    try:
        return {
            "group_by": group_by,
            "results": queries.aggregate(
                request.app.state.driver, group_by, limit=limit
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc


@app.post("/query")
def hybrid_query(payload: QueryRequest, request: Request):
    filters = payload.filters
    plan = None
    filter_source = "user" if filters else "none"

    if (
        filters is None
        and payload.use_llm
        and config.LLM_API_KEY
        and config.LLM_MODEL
    ):
        try:
            plan = extract_plan(payload.query)
        except LLMError as exc:
            logger.warning("Query understanding dilewati: %s", exc)

        if plan is not None:
            filters = dict(plan.filters)
            if plan.exclude_keywords:
                filters["exclude_keywords"] = plan.exclude_keywords
            filters = filters or None
            filter_source = "llm" if filters else "none"

            if plan.needs_clarification:
                return {
                    "query": payload.query,
                    "clarification": plan.needs_clarification,
                    "applied_filters": {},
                    "assumptions": plan.assumptions,
                    "filter_source": "llm",
                    "results": [],
                }

            if plan.intent == "definition":
                definition = _resolve_definition(payload.query, plan)
                if definition:
                    related: list[dict[str, Any]] = []
                    related_filter = (
                        {"keyword": definition["name"]}
                        if definition["kind"] == "keyword"
                        else None
                    )
                    if related_filter:
                        try:
                            related = hybrid_search(
                                payload.query,
                                related_filter,
                                payload.top_k,
                                driver=request.app.state.driver,
                                use_vector=False,
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("Kartu terkait tidak diambil: %s", exc)
                    generated = _maybe_answer(
                        payload, plan, related, definition=definition
                    )
                    return {
                        "query": payload.query,
                        "definition": definition,
                        "applied_filters": related_filter or {},
                        "assumptions": plan.assumptions,
                        "filter_source": "llm",
                        "answer": generated["answer"] if generated else None,
                        "sources": _sources(
                            related, generated["used_sources"]
                        )
                        if generated
                        else [],
                        "results": related,
                    }

    try:
        results = hybrid_search(
            payload.query,
            filters,
            payload.top_k,
            driver=request.app.state.driver,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503, detail=f"Hybrid retrieval error: {exc}"
        ) from exc

    generated = _maybe_answer(payload, plan, results)
    return {
        "query": payload.query,
        "filters": filters or {},
        "applied_filters": filters or {},
        "assumptions": plan.assumptions if plan else [],
        "filter_source": filter_source,
        "answer": generated["answer"] if generated else None,
        "sources": _sources(results, generated["used_sources"])
        if generated
        else [],
        "results": results,
    }
