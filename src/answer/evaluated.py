"""Pipeline jawaban yang memakai retriever dan generation evaluation v0.5."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.api import llm
from src.answer.pipeline import plan_query
from src.generation.answers import fallback_answer, response_status
from src.generation.context import context_hash, serialize_contexts
from src.generation.definitions import definition_answer
from src.retrieval.evaluated import MODES, EvaluatedRetriever
from src.retrieval.graph_provider import get_default_provider
from src.retrieval.relation_evidence import collect_relation_evidence

_CODE_RE = re.compile(r"\b\d{2}[A-Z]{2}\d{3}(?:T\d+)?\b")
_OPERATION = {
    "definition": "definition",
    "card": "card",
    "relation": "relation",
    "filter": "filter",
    "semantic": "semantic",
    "refusal": "semantic",
}


@dataclass
class EvaluatedAnswer:
    answer: str
    cards: list[dict[str, Any]]
    answer_type: str
    retrieval_mode: str
    response_status: str
    llm_used: bool
    citations: list[str]
    contexts: list[str]
    context_hash: str
    context_count: int
    operation: str
    filters: dict[str, Any] = field(default_factory=dict)
    blocks: list[dict[str, Any]] = field(default_factory=list)
    retrieval_meta: dict[str, Any] = field(default_factory=dict)
    generation_model: str = ""


def answer_query_evaluated(
    query: str,
    *,
    driver: Any,
    retrieval_mode: str = "hybrid",
    top_k: int = 10,
    graph_provider: Any | None = None,
    qdrant: Any | None = None,
) -> EvaluatedAnswer:
    if retrieval_mode not in MODES:
        raise ValueError(f"mode retrieval tidak dikenal: {retrieval_mode}")

    plan = plan_query(query, {})
    operation = _OPERATION.get(plan.operation, "semantic")
    definition = definition_answer(query) if plan.operation == "definition" else None

    if plan.operation == "refusal":
        answer = "Bukti tidak cukup."
        return EvaluatedAnswer(
            answer=answer,
            cards=[],
            answer_type=plan.answer_type,
            retrieval_mode=retrieval_mode,
            response_status="refusal",
            llm_used=False,
            citations=[],
            contexts=[],
            context_hash=context_hash([]),
            context_count=0,
            operation=operation,
            filters=plan.filters,
            blocks=[{"type": "paragraph", "text": answer}],
            retrieval_meta={},
            generation_model="",
        )

    if qdrant is None:
        from src.vector.load import get_client

        qdrant = get_client()
    provider = graph_provider or get_default_provider()
    retriever = EvaluatedRetriever(
        driver=driver,
        qdrant=qdrant,
        provider=provider,
        top_k=top_k,
        strict_cypher=True,
    )
    retrieval = retriever.retrieve(query, retrieval_mode)
    cards = retrieval.cards
    relation_evidence = (
        collect_relation_evidence(driver, retrieval.codes)
        if driver is not None and operation == "relation"
        else []
    )
    contexts = serialize_contexts(cards, relation_evidence)
    if definition:
        # Definisi resmi ikut masuk sebagai context tambahan; retrieval tetap
        # berjalan agar kartu pendukung tetap tersedia di UI.
        contexts = [definition, *contexts]
    result = llm.generate_answer_result(
        query,
        cards,
        operation=operation,
        context_text=definition,
        relation_evidence=relation_evidence,
    )
    fallback_used = result.answer is None and not definition
    answer = result.answer or definition or fallback_answer(cards)
    status = "normal" if (result.answer is None and definition) else response_status(
        answer, fallback_used=fallback_used
    )
    citations = sorted(set(_CODE_RE.findall(answer)))
    return EvaluatedAnswer(
        answer=answer,
        cards=cards,
        answer_type=plan.answer_type,
        retrieval_mode=retrieval_mode,
        response_status=status,
        llm_used=result.answer is not None,
        citations=citations,
        contexts=contexts,
        context_hash=context_hash(contexts, relation_evidence=relation_evidence),
        context_count=len(cards),
        operation=operation,
        filters=plan.filters,
        blocks=[{"type": "paragraph", "text": answer}],
        retrieval_meta=retrieval.meta(),
        generation_model=config_model(),
    )


def config_model() -> str:
    from src.common import config

    return config.API_LLM_MODEL
