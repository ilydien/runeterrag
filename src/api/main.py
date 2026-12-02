"""API RuneTerraG: graph, vector, hybrid retrieval, dan answer generation.

Endpoint utama:
- GET /health
- GET /cards/{card_code}
- GET /search
- GET /related/{card_code}
- GET /aggregate
- POST /vector/search
- POST /hybrid/search
- POST /query
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from neo4j import GraphDatabase
from pydantic import BaseModel, Field

from src.api import llm
from src.common import config
from src.graph import queries
from src.retrieval.hybrid import hybrid_search
from src.retrieval.router import intent_aware_search
from src.retrieval.intent import parse_query_filters


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    yield
    app.state.driver.close()


app = FastAPI(title="RuneTerraG API", version="0.1.0", lifespan=lifespan)

# Frontend statis (web/) berjalan di port berbeda saat demo lokal.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    filters: dict[str, Any] | None = None


@app.get("/health")
def health(request: Request):
    driver = request.app.state.driver
    result: dict[str, Any] = {"status": "ok", "neo4j": "down", "qdrant": "down"}
    try:
        driver.verify_connectivity()
        result["neo4j"] = "up"
    except Exception as exc:  # noqa: BLE001 - ingin tampilkan pesan asli
        result["status"] = "degraded"
        result["neo4j_error"] = str(exc)

    try:
        from src.vector.load import get_client

        get_client().get_collections()
        result["qdrant"] = "up"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "degraded"
        result["qdrant_error"] = str(exc)

    if result["status"] != "ok":
        return JSONResponse(status_code=503, content=result)
    return result


@app.get("/cards/{card_code}")
def get_card(card_code: str, request: Request):
    try:
        result = queries.detail(request.app.state.driver, card_code)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc
    if not result.get("card"):
        raise HTTPException(status_code=404, detail="Card not found")
    return result


@app.get("/stats")
def graph_stats(request: Request):
    driver = request.app.state.driver
    try:
        with driver.session(database=config.NEO4J_DATABASE) as session:
            cards = session.run(
                "MATCH (c:Card) RETURN count(c) AS n"
            ).single()["n"]
            edges = session.run(
                "MATCH ()-[r]->() RETURN count(r) AS n"
            ).single()["n"]
            regions = session.run(
                "MATCH (n:Region) RETURN count(n) AS n"
            ).single()["n"]
            keywords = session.run(
                "MATCH (n:Keyword) RETURN count(n) AS n"
            ).single()["n"]
            textless = session.run(
                "MATCH (c:Card) WHERE NOT c.hasNativeText RETURN count(c) AS n"
            ).single()["n"]
            collectible = session.run(
                "MATCH (c:Card) WHERE c.collectible RETURN count(c) AS n"
            ).single()["n"]
        return {
            "cards": cards,
            "edges": edges,
            "regions": regions,
            "keywords": keywords,
            "textless": textless,
            "collectible": collectible,
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc


@app.get("/meta")
def meta():
    try:
        with config.GLOBALS_FILE.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Globals error: {exc}") from exc

    return {
        "regions": [
            {
                "name": item.get("name"),
                "nameRef": item.get("nameRef"),
                "abbreviation": item.get("abbreviation"),
            }
            for item in data.get("regions", [])
        ],
        "keywords": [
            {
                "name": item.get("name"),
                "nameRef": item.get("nameRef"),
                "description": item.get("description", ""),
            }
            for item in data.get("keywords", [])
        ],
        "sets": [
            {"name": item.get("name"), "nameRef": item.get("nameRef")}
            for item in data.get("sets", [])
        ],
        "formats": [
            {"name": item.get("name"), "nameRef": item.get("nameRef")}
            for item in data.get("formats", [])
        ],
        "rarities": [
            {"name": item.get("name"), "nameRef": item.get("nameRef")}
            for item in data.get("rarities", [])
        ],
    }


@app.get("/keywords/{name}")
def keyword_detail(name: str, request: Request):
    driver = request.app.state.driver
    cypher = """
    MATCH (k:Keyword)
    WHERE toLower(k.name) = toLower($name)
    OPTIONAL MATCH (c:Card)-[:HAS_KEYWORD]->(k)
    RETURN k, count(c) AS cardCount
    """
    try:
        with driver.session(database=config.NEO4J_DATABASE) as session:
            record = session.run(cypher, name=name).single()
        if not record:
            raise HTTPException(status_code=404, detail="Keyword not found")
        return {
            "keyword": dict(record["k"]),
            "cardCount": record["cardCount"],
        }
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc


@app.get("/mentions/{card_code}")
def card_mentions(card_code: str, request: Request):
    try:
        return {
            "card_code": card_code,
            "results": queries.mentions_of(
                request.app.state.driver, card_code
            ),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Neo4j error: {exc}") from exc


@app.get("/search")
def search_cards(
    request: Request,
    type: str | None = None,
    supertype: str | None = None,
    region: str | None = None,
    keyword: str | None = None,
    set: str | None = None,
    rarity: str | None = None,
    text: str | None = None,
    max_cost: int | None = Query(default=None, ge=0),
    min_attack: int | None = Query(default=None, ge=0),
    max_attack: int | None = Query(default=None, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
):
    filters = {
        key: value
        for key, value in {
            "type": type,
            "supertype": supertype,
            "region": region,
            "keyword": keyword,
            "set": set,
            "rarity": rarity,
            "text": text,
            "max_cost": max_cost,
            "min_attack": min_attack,
            "max_attack": max_attack,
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


def _fallback_answer(query: str, cards: list[dict[str, Any]]) -> str:
    if not cards:
        return (
            f"Tidak ada kartu yang cukup relevan untuk pertanyaan \"{query}\". "
            "Coba sebutkan nama kartu, keyword, region, atau batas biaya."
        )
    top = cards[:5]
    listing = ", ".join(
        f"{card.get('name')} ({card.get('cardCode') or card.get('card_code')})"
        for card in top
        if card.get("name")
    )
    route_labels = {
        "graph_references": "relasi REFERENCES di graph",
        "graph_level_up": "relasi ASSOCIATED_WITH role LEVELS_INTO",
        "graph_champion_spell": "relasi ASSOCIATED_WITH role CHAMPION_SPELL",
        "graph_attributes": "filter atribut di graph",
        "vector_fallback": "pencarian vector semantik",
    }
    route = str((cards[0] or {}).get("_route") or "")
    source = route_labels.get(route, "pencarian hybrid graph dan vector")
    return (
        f"Berdasarkan {source}, kandidat paling relevan "
        f"untuk \"{query}\" adalah {listing}. "
        f"Total kandidat yang dikembalikan: {len(cards)}."
    )


def _compact_evidence(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for card in cards:
        code = card.get("cardCode") or card.get("card_code")
        if not code:
            continue
        evidence.append(
            {
                "card_code": code,
                "name": card.get("name"),
                "sources": card.get("sources", []),
                "fusion_score": card.get("fusion_score"),
                "related": card.get("related", []),
            }
        )
    return evidence


def _answer_response(
    query: str,
    cards: list[dict[str, Any]],
    filters: dict[str, Any] | None,
) -> dict[str, Any]:
    generated = llm.generate_answer(query, cards)
    answer = generated or _fallback_answer(query, cards)
    citations = [
        card.get("cardCode") or card.get("card_code")
        for card in cards
        if card.get("cardCode") or card.get("card_code")
    ]
    return {
        "query": query,
        "answer": answer,
        "citations": citations,
        "cards": cards,
        "evidence": _compact_evidence(cards),
        "filters": filters or {},
        "llm_used": generated is not None,
    }


@app.post("/vector/search")
def vector_search_endpoint(payload: QueryRequest):
    try:
        from src.vector.search import vector_search

        filters = {**parse_query_filters(payload.query), **(payload.filters or {})}
        return {
            "query": payload.query,
            "filters": filters,
            "results": vector_search(
                payload.query,
                filters=filters or None,
                top_k=payload.top_k,
            ),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"Vector search error: {exc}",
        ) from exc


@app.post("/hybrid/search")
def hybrid_search_endpoint(payload: QueryRequest, request: Request):
    try:
        filters = {**parse_query_filters(payload.query), **(payload.filters or {})}
        return {
            "query": payload.query,
            "filters": filters,
            "results": hybrid_search(
                payload.query,
                top_k=payload.top_k,
                filters=filters,
                driver=request.app.state.driver,
            ),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"Hybrid search error: {exc}",
        ) from exc


@app.post("/query")
def hybrid_query(payload: QueryRequest, request: Request):
    filters = {**parse_query_filters(payload.query), **(payload.filters or {})}
    try:
        cards = intent_aware_search(
            payload.query,
            top_k=payload.top_k,
            filters=filters,
            driver=request.app.state.driver,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval error: {exc}",
        ) from exc
    return _answer_response(payload.query, cards, filters)
